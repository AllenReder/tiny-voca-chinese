# From tiny-voca (Apache-2.0), src/tiny_voca/train.py. Changed for tiny-voca-chinese: Mandarin inventory; no
# budget / deadline / branching options; the exported model is written in this package's checkpoint format.
"""Train the acoustic model on the manifests written by training/annotate.py.

    python -m training.train --data data/ann --output runs/zh5m

Token durations come from the manifests and must cover the acoustic frames exactly: there is no learned aligner.
The waveform discriminators and the auxiliary mel head are used only in training. Writes <output>/model.pt (load it
with `tiny-voca-chinese --model` or TTS(model_path)), last.pt (full training state, for --resume) and metrics.jsonl.
"""

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F
from tiny_voca_chinese._vendor.tiny_voca.config import Config
from tiny_voca_chinese._vendor.tiny_voca.model import TinyVoca
from tiny_voca_chinese.tts import CHECKPOINT_FORMAT
from .data import AnnotatedDataset, BucketSampler, collate
from .losses import Discriminators, SpectralLoss, discriminator_loss, generator_gan_loss, masked_mean

WEIGHTS = {"duration": 1.0, "pause": 1.0, "pitch": 2.0, "pitch_spread": 2.0, "voicing": 1.0, "energy": 1.0, "mel_head": 2.0,
           "stft": 2.0, "mel": 10.0}
SEMITONES = 12 / math.log(2)


def masked_std(value, mask):
    """Standard deviation per row over the masked positions, [B]."""
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


class TrainingSystem(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = TinyVoca(config)
        self.mel_head = nn.Linear(config.channels, config.n_mels)   # auxiliary, not exported
        self.spectral = SpectralLoss(config.sample_rate)

    def objective(self, batch, teacher_probability, weights=WEIGHTS, random_phase=True):
        """Loss on full utterances. Returns ``(loss, terms, auxiliary)``.

        ``teacher_probability`` is the per-utterance chance that the acoustic
        decoder is conditioned on recorded pitch/voicing/energy; otherwise it
        gets the model's own (detached) predictions, exactly as at inference.
        The oscillator always follows the recorded pitch here, because the
        waveform target does.
        """
        m, c = self.model, self.model.config
        hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"])
        output = m.duration(hidden, token_mask).float()
        # Length is learned only where a token has frames; whether a pause-capable
        # token has any is a separate yes/no target.
        present = batch["durations"] > 0
        duration = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), token_mask & present)
        pausable = token_mask & ~m.phone_tokens[batch["tokens"]]
        pause = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)
        frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["speakers"])
        if not torch.equal(lengths, batch["frame_lengths"]):
            raise ValueError("durations do not sum to the acoustic frame count")
        prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        # Recorded pitch counts fully; interpolated stretches only keep the curve continuous.
        pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
        # An absolute-error fit alone predicts a flatter contour than people speak
        # (about three quarters of the recorded spread on held-out text). Match each
        # utterance's pitch spread as well, the classic global-variance correction.
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        predicted_spread, recorded_spread = masked_std(prediction[..., 0], sung), masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((predicted_spread - recorded_spread).abs(), enough)
        voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)
        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        condition = torch.where(teacher[:, None, None], target, m.hard_prosody(prediction.detach()))
        acoustic = m.decode(prosody_hidden, condition.to(prosody_hidden.dtype), frame_mask)
        mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head = masked_mean((self.mel_head(acoustic).float() - mel_target).abs().mean(-1), frame_mask)
        phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
        wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=phase)
        stft, mel = self.spectral(wave, batch["wave"], lengths * c.hop)
        terms = dict(duration=duration, pause=pause, pitch=pitch, pitch_spread=pitch_spread, voicing=voicing, energy=energy,
                     mel_head=mel_head, stft=stft, mel=mel)
        loss = sum(weights[name] * value for name, value in terms.items())
        with torch.no_grad():
            voiced = sung
            predicted = m.predict_durations(hidden, token_mask, batch["tokens"])
            predicted_frames = predicted.sum(1)
            pause_frames = (batch["durations"] * pausable).sum().clamp_min(1)
            terms.update(
                base_loss=loss.detach(), teacher_fraction=teacher.float().mean(),
                pitch_error_semitones=SEMITONES * masked_mean((prediction[..., 0] - target[..., 0]).abs(), voiced),
                pitch_spread_ratio=masked_mean(predicted_spread / recorded_spread.clamp_min(1e-3), enough),
                voicing_accuracy=masked_mean(((prediction[..., 1] > 0) == target[..., 1].bool()).float(), frame_mask),
                pause_accuracy=masked_mean(((output[..., 1] > 0) == present).float(), pausable),
                pause_length_ratio=(predicted * pausable).sum() / pause_frames,
                duration_length_ratio=(predicted_frames / lengths).mean(),
                duration_length_error=((predicted_frames - lengths).abs() / lengths).mean())
        return loss, terms, {"wave": wave, "reconstruction": weights["stft"] * stft + weights["mel"] * mel}


def crops(fake, real, lengths, size, count):
    """Aligned random windows [B*count, size] from generated and recorded audio,
    plus the sample indices they cover ([B, count*size])."""
    size = min(size, int(lengths.min()))
    start = (torch.rand(len(lengths), count, device=fake.device) * (lengths[:, None] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index


def learning_rate(step, base, warmup, half_life):
    """Linear warm-up, then halving every ``half_life`` steps."""
    return base * min(1.0, (step + 1) / max(warmup, 1)) * 0.5 ** (step / half_life)


def teacher_probability(step, hold, ramp, final):
    """1 while the prosody predictor is still poor, then down to ``final``."""
    return 1.0 if step < hold else max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe):
    weights = recipe["weights"]
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step, recipe["learning_rate"], recipe["warmup"], recipe["lr_half_life"])
    for group in critic_optimizer.param_groups:
        group["lr"] = learning_rate(step, recipe["learning_rate"], 1, recipe["lr_half_life"])
    optimizer.zero_grad(set_to_none=True)
    probability = teacher_probability(step, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"])
    loss, metrics, auxiliary = system.objective(batch, probability, weights)
    if step >= recipe["gan_start"]:
        wave = auxiliary["wave"]
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * system.model.config.hop, recipe["crop_samples"], recipe["crops"])
        critic_optimizer.zero_grad(set_to_none=True)
        d_loss = discriminator_loss(critics(real), critics(fake.detach()))
        d_loss.backward()
        nn.utils.clip_grad_norm_(critics.parameters(), 10, error_if_nonfinite=True)
        critic_optimizer.step()
        critics.requires_grad_(False)
        try:
            with torch.no_grad():
                real_features = critics(real)
            adversarial, matching = generator_gan_loss(real_features, critics(fake))
            gan = adversarial + recipe["feature_matching"] * matching
            # Fixed weights cannot balance these terms: measured at the waveform, the
            # adversarial gradient was under 1% of the spectral one, i.e. switched off.
            # Scale the GAN term so that, inside the windows the critics saw, its
            # gradient is ``gan_ratio`` times the reconstruction gradient.
            reconstruction_gradient = torch.autograd.grad(auxiliary["reconstruction"], wave, retain_graph=True)[0].gather(1, index)
            gan_gradient = torch.autograd.grad(gan, wave, retain_graph=True)[0].gather(1, index)
            ramp = min(1.0, (step - recipe["gan_start"] + 1) / max(recipe["gan_ramp"], 1))
            scale = (recipe["gan_ratio"] * ramp * reconstruction_gradient.norm() / gan_gradient.norm().clamp_min(1e-12))
            scale = scale.clamp(max=recipe["gan_scale_max"]).detach()
            loss = loss + scale * gan
            metrics.update(discriminator=d_loss, adversarial=adversarial, feature_matching=matching, gan_scale=scale)
            loss.backward()
        finally:
            critics.requires_grad_(True)
    else:
        loss.backward()
    grad = nn.utils.clip_grad_norm_(system.parameters(), recipe["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {**{k: float(v.detach()) for k, v in metrics.items()}, "loss": float(loss.detach()), "grad_norm": float(grad),
            "frames": int(batch["frame_lengths"].sum()), "utterances": len(batch["frame_lengths"])}


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def export_model(model, path, step):
    atomic_save({"format": CHECKPOINT_FORMAT, "config": model.config.to_dict(),
                 "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "info": {"step": step}}, path)


def balanced_indices(dataset, limit):
    """Stable round-robin over voices, independent of manifest order."""
    groups = defaultdict(list)
    for i, row in enumerate(dataset.rows):
        groups[row["speaker"]].append(i)
    limit = min(max(limit, len(groups)), len(dataset.rows))
    selected = []
    for offset in range(limit):
        for voice in sorted(groups):
            if offset < len(groups[voice]):
                selected.append(groups[voice][offset])
                if len(selected) == limit:
                    return selected
    return selected


def check_leakage(train, validation):
    ids = {r["id"] for r in train.rows}
    texts = defaultdict(list)
    for row in train.rows:
        texts[row["text_hash"]].append(row["id"])
    collisions = []
    for row in validation.rows:
        if row["id"] in ids or row["text_hash"] in texts:
            collisions.append({"validation_id": row["id"], "train_ids": texts.get(row["text_hash"], [])[:3], "text": row.get("text", "")[:160]})
            if len(collisions) == 5:
                break
    if collisions:
        raise ValueError("a validation text is also in the training set, e.g. " + json.dumps(collisions, ensure_ascii=False))


@torch.no_grad()
def validate(system, dataset, indices, device, weights=WEIGHTS, batch_size=8):
    """Held-out metrics on a fixed balanced subset.

    ``teacher_forced`` conditions the decoder on recorded prosody, ``predicted``
    on the model's own; both use recorded durations and pitch for the oscillator
    so the spectra are comparable with the recording. Durations, pauses, pitch
    and voicing errors are those of the free-running predictors.
    """
    system.eval()
    order = sorted(indices, key=lambda i: dataset.lengths[i])
    totals, weight = defaultdict(float), 0
    for start in range(0, len(order), batch_size):
        batch = collate([dataset[i] for i in order[start:start + batch_size]], device)
        size = len(batch["frame_lengths"])
        for name, probability in (("teacher_forced", 1.0), ("predicted", 0.0)):
            _, metrics, _ = system.objective(batch, probability, weights, random_phase=False)
            totals[f"validation_{name}_mel"] += float(metrics["mel"]) * size
            totals[f"validation_{name}_stft"] += float(metrics["stft"]) * size
        for key in ("duration", "pause_accuracy", "pause_length_ratio", "pitch_error_semitones", "pitch_spread_ratio", "voicing_accuracy",
                    "duration_length_ratio", "duration_length_error"):
            totals["validation_" + key] += float(metrics[key]) * size
        weight += size
    system.train()
    return {key: value / weight for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Directory with train.jsonl, validation.jsonl and features/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=104000)
    parser.add_argument("--batch-frames", type=int, default=9000, help="Padded acoustic frames per batch")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--lr-half-life", type=float, default=100000)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--weights", type=json.loads, default={}, help="JSON overrides for the loss weights, e.g. '{\"mel\": 5}'")
    parser.add_argument("--gan-start", type=int, default=8000)
    parser.add_argument("--gan-ratio", type=float, default=0.7, help="Adversarial gradient as a fraction of the reconstruction gradient at the waveform")
    parser.add_argument("--gan-ramp", type=int, default=3000, help="Steps over which the adversarial term fades in while the critics warm up")
    parser.add_argument("--feature-matching", type=float, default=30.0, help="Feature-matching weight inside the adversarial term")
    parser.add_argument("--gan-scale-max", type=float, default=2000.0)
    parser.add_argument("--crop-samples", type=int, default=8192)
    parser.add_argument("--crops", type=int, default=2, help="Discriminator windows per utterance")
    parser.add_argument("--teacher-hold", type=int, default=3000, help="Steps with recorded prosody conditioning only")
    parser.add_argument("--teacher-ramp", type=int, default=7000)
    parser.add_argument("--teacher-final", type=float, default=0.0, help="Share of utterances still conditioned on recorded prosody "
                        "after the ramp (0 = the decoder sees only what it gets at inference)")
    parser.add_argument("--validation-size", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--keep-every", type=int, default=10000, help="Keep a numbered checkpoint at this interval and at the GAN boundary")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--resume", action="store_true", help="Continue from <output>/last.pt (same recipe, data and configuration)")
    parser.add_argument("--recorded-voicing", action="store_true", help="Use the pitch tracker's voicing as it is, "
                        "without marking vowel frames voiced")
    parser.add_argument("--no-preload", action="store_true", help="Load feature files lazily instead of before the first step")
    args = parser.parse_args()
    if min(args.steps, args.batch_frames, args.max_batch, args.save_every, args.keep_every, args.log_every, args.crops, args.gan_ramp) < 1:
        parser.error("steps, batch limits and intervals must be positive")
    if args.learning_rate <= 0 or args.lr_half_life <= 0 or not 0 <= args.teacher_final <= 1:
        parser.error("learning rate and half life must be positive; teacher_final in [0, 1]")
    if set(args.weights) - set(WEIGHTS) or min(args.gan_ratio, args.feature_matching, args.gan_scale_max) < 0:
        parser.error(f"--weights may only override {sorted(WEIGHTS)}; GAN settings must be non-negative")

    c = Config.from_dict(json.loads(args.config.read_text()))
    cuda = str(args.device).startswith("cuda")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    train = AnnotatedDataset(args.data / "train.jsonl", c, voiced_vowels=not args.recorded_voicing)
    validation = AnnotatedDataset(args.data / "validation.jsonl", c, voiced_vowels=not args.recorded_voicing)
    check_leakage(train, validation)
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("output directory is not empty; use --resume or a new directory")
    validation_indices = balanced_indices(validation, args.validation_size)
    if not args.no_preload:
        train.preload()
        validation.preload(validation_indices)
    system, critics = TrainingSystem(c).to(args.device), Discriminators().to(args.device)
    count = sum(p.numel() for p in system.model.parameters())
    optimizer = torch.optim.AdamW(system.parameters(), lr=args.learning_rate, betas=(0.8, 0.99), weight_decay=0.01)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=args.learning_rate, betas=(0.8, 0.99), weight_decay=0.0)
    sampler = BucketSampler(train.lengths, args.batch_frames, args.max_batch, args.seed)
    fingerprints = [train.fingerprint, validation.fingerprint]
    recipe = {key: getattr(args, key) for key in ("batch_frames", "max_batch", "learning_rate", "warmup", "lr_half_life", "grad_clip",
                                                   "gan_start", "gan_ratio", "gan_ramp", "feature_matching", "gan_scale_max",
                                                   "crop_samples", "crops", "teacher_hold", "teacher_ramp", "teacher_final",
                                                   "validation_size", "seed")}
    recipe["voiced_vowel_targets"] = not args.recorded_voicing
    recipe["weights"] = {**WEIGHTS, **{key: float(value) for key, value in args.weights.items()}}
    step = 0
    if args.resume:
        state = torch.load(args.output / "last.pt", map_location=args.device, weights_only=True)
        if state["config"] != c.to_dict() or state["datasets"] != fingerprints or state["recipe"] != recipe:
            raise ValueError("--resume needs the same configuration, data and recipe as the interrupted run")
        system.load_state_dict(state["system"])
        critics.load_state_dict(state["critics"])
        optimizer.load_state_dict(state["optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        sampler.load_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        step = state["step"]
    if step >= args.steps:
        raise ValueError("checkpoint already reached requested total steps")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n")
    (args.output / "recipe.json").write_text(json.dumps({**recipe, "train_utterances": len(train), "datasets": fingerprints}, indent=2) + "\n")
    print(json.dumps({"inference_parameters": count, "training_only_parameters": sum(p.numel() for p in system.mel_head.parameters())
                      + sum(p.numel() for p in critics.parameters()), "train_utterances": len(train), "start_step": step}), flush=True)
    start = time.monotonic()
    system.train()

    def snapshot():
        return {"config": c.to_dict(), "step": step, "datasets": fingerprints, "recipe": recipe, "system": system.state_dict(),
                "critics": critics.state_dict(), "optimizer": optimizer.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                "sampler": sampler.state(), "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if cuda else None}
    if step == args.gan_start and not args.resume:
        atomic_save(snapshot(), args.output / f"step-{step:08d}.pt")
    window, window_steps, window_start = defaultdict(float), 0, time.monotonic()
    while step < args.steps:
        batch = collate([train[i] for i in sampler.next()], args.device)
        metrics = optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe)
        step += 1
        for key, value in metrics.items():
            window[key] += value
        window_steps += 1
        retain = step == args.gan_start or step % args.keep_every == 0
        save = step % args.save_every == 0 or step == args.steps or retain
        if step % args.log_every == 0 or save:
            if cuda:
                torch.cuda.synchronize()
            seconds = time.monotonic() - window_start
            record = {key: (value if key in ("frames", "utterances") else value / window_steps) for key, value in window.items()}
            record.update(step=step, elapsed_seconds=time.monotonic() - start, steps_per_second=window_steps / max(seconds, 1e-9),
                          audio_seconds_per_second=window["frames"] * c.hop / c.sample_rate / max(seconds, 1e-9),
                          learning_rate=optimizer.param_groups[0]["lr"])
            if save:
                record.update(validate(system, validation, validation_indices, args.device, recipe["weights"]))
                state = snapshot()
                atomic_save(state, args.output / "last.pt")
                export_model(system.model, args.output / "model.pt", step)
                if retain:
                    atomic_save(state, args.output / f"step-{step:08d}.pt")
            with (args.output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            window, window_steps, window_start = defaultdict(float), 0, time.monotonic()


if __name__ == "__main__":
    main()
