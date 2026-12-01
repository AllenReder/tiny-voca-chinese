"""The model of _vendor/tiny_voca/model.py in MLX (Apple silicon), synthesis of one utterance, without PyTorch.

    python -m tiny_voca_chinese.mlx_model model.pt model.safetensors   # convert a PyTorch checkpoint (optional)

Audio differs from the PyTorch backend only in the noise samples, which come from MLX's generator.
"""
import json
import math
import os
import sys

os.environ.setdefault('MLX_ENABLE_TF32', '0')  # full float32 matmul; the reduced-precision default (M5) shifts durations

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

from ._vendor.tiny_voca.config import Config, UtteranceTooLong  # noqa: E402
from .symbols import PHONE_IDS, SYMBOL_TO_ID, VOWELS  # noqa: E402

CHECKPOINT_FORMAT = 'tiny-voca-chinese/1'


def read(path):
    """(weights, metadata) from a .safetensors file, or from a PyTorch checkpoint (needs torch)."""
    if path.endswith('.safetensors'):
        weights, meta = mx.load(path, return_metadata=True)
    else:
        import torch
        state = torch.load(path, map_location='cpu', weights_only=True)
        # convolution kernels: [out, in, width] -> [out, width, in]
        weights = {k: mx.array(v.numpy().transpose(0, 2, 1) if v.ndim == 3 else v.numpy()) for k, v in state['model'].items()}
        meta = {'format': str(state.get('format')), 'config': json.dumps(state['config']), 'info': json.dumps(state.get('info', {}))}
    if meta.get('format') != CHECKPOINT_FORMAT:
        raise ValueError(f'{path}: not a {CHECKPOINT_FORMAT} checkpoint')
    return weights, meta


def pulse_train(f0, sample_rate, hop, limit):
    """Band-limited pulse train with unit power, as in model.py. The phase needs float64, which MLX has only on
    the CPU, so this runs in numpy."""
    knots = np.log(np.maximum(f0.astype(np.float64), 1.0))
    knots = np.append(knots, knots[-1])
    position = np.arange(len(f0) * hop, dtype=np.float64) / hop
    low = np.floor(position).astype(np.int64)
    weight = position - low
    frequency = np.exp(knots[low] * (1 - weight) + knots[low + 1] * weight)
    theta = np.remainder(2 * np.pi * np.cumsum(frequency / sample_rate), 2 * np.pi)
    harmonics = np.maximum(limit * sample_rate / frequency, 1.0)
    whole = np.floor(harmonics)
    denominator = 2 * np.sin(theta / 2)
    tiny = np.abs(denominator) < 1e-7
    core = np.where(tiny, whole, np.sin((whole + 0.5) * theta) / np.where(tiny, 1.0, denominator) - 0.5)
    wave = core + (harmonics - whole) * np.cos((whole + 1) * theta)
    return (wave * np.sqrt(2.0 / harmonics)).astype(np.float32)


def response(cepstrum):
    """Complex frequency response exp(FFT(cepstrum))."""
    s = mx.fft.rfft(cepstrum, axis=-1)
    gain = mx.exp(mx.clip(s.real, -14, 6))
    return gain * mx.cos(s.imag) + 1j * (gain * mx.sin(s.imag))


def shape(source, resp, fft, window):
    """Time-varying filter in the STFT domain (window = 4 hops): SourceFilter._shape for one utterance."""
    hop, n = fft // 4, source.shape[0]
    chunks = mx.pad(source, (fft // 2, fft)).reshape(-1, hop)  # centre padding + half a window of trailing zeros
    m = chunks.shape[0]
    frames = mx.concatenate([chunks[k:m - 3 + k] for k in range(4)], axis=1) * window
    y = mx.fft.irfft(mx.fft.rfft(frames, axis=-1) * resp, n=fft, axis=-1) * window

    def overlap_add(z):
        return sum(mx.pad(z[:, k * hop:(k + 1) * hop], ((k, 3 - k), (0, 0))) for k in range(4))
    out = overlap_add(y) / overlap_add(mx.broadcast_to(window * window, y.shape))
    return out.reshape(-1)[fft // 2:fft // 2 + n]


class Model:
    def __init__(self, path):
        self.w, meta = read(path)
        mx.eval(self.w)
        self.config = c = Config.from_dict(json.loads(meta['config']))
        self.info = json.loads(meta.get('info', '{}'))

        def lifter(size, first):
            scale = 1.0 / (1.0 + np.arange(first, first + size, dtype=np.float32) / 4)
            if first == 0:
                scale[0] = 2.0
            return scale

        def hann(n):
            return mx.array((0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32))
        self.harmonic_lifter = mx.array(np.concatenate((lifter(c.cep_causal, 0), lifter(c.cep_anti, 1))))
        self.noise_lifter = mx.array(lifter(c.noise_cep, 0))
        self.synth_window, self.noise_window = hann(c.synth_fft), hann(c.noise_fft)
        self.phones = np.zeros(c.vocab_size, dtype=bool)
        self.phones[sorted(PHONE_IDS)] = True
        self.vowels = np.zeros(c.vocab_size, dtype=bool)
        self.vowels[[SYMBOL_TO_ID[v] for v in VOWELS]] = True

    def linear(self, name, x):
        return mx.addmm(self.w[name + '.bias'], x, self.w[name + '.weight'].T)

    def norm(self, name, x):
        return mx.fast.layer_norm(x, self.w[name + '.weight'], self.w[name + '.bias'], 1e-5)

    def conv(self, name, x, groups=1):
        kernel = self.w[name + '.weight']
        return mx.conv1d(x[None], kernel, padding=kernel.shape[1] // 2, groups=groups)[0] + self.w[name + '.bias']

    def stack(self, name, x, layers):
        c, t = self.config, x.shape[0]
        d = c.channels // c.heads
        angle = mx.arange(t)[:, None] * (1.0 / (10000 ** (mx.arange(0, d, 2) / d)))[None]
        cos, sin = mx.cos(angle), mx.sin(angle)

        def rotate(z):
            a, b = z[..., 0::2], z[..., 1::2]
            return mx.stack((a * cos - b * sin, a * sin + b * cos), axis=-1).reshape(z.shape)
        for i in range(layers):
            b = f'{name}.blocks.{i}'
            q, k, v = self.linear(b + '.attention.qkv', self.norm(b + '.norm1', x)).reshape(t, 3, c.heads, d).transpose(1, 2, 0, 3)
            y = mx.fast.scaled_dot_product_attention(rotate(q)[None], rotate(k)[None], v[None], scale=d ** -0.5)[0]
            x = x + self.linear(b + '.attention.out', y.transpose(1, 0, 2).reshape(t, c.channels))
            y = self.conv(b + '.depthwise', self.norm(b + '.norm2', x), groups=c.channels)
            x = x + self.linear(b + '.project', nn.gelu(self.linear(b + '.expand', y)))
        return self.norm(name + '.norm', x)

    def synthesize(self, ids, tones, speed=1.0, seed=0):
        """Token ids and tones of one utterance -> float32 numpy waveform (TinyVoca.synthesize with its defaults)."""
        if not math.isfinite(speed) or not 0.25 <= speed <= 4:
            raise ValueError('speed must be between 0.25 and 4')
        c, w = self.config, self.w
        ids = np.asarray(ids)
        x = w['tokens.weight'][mx.array(ids)] + w['stress.weight'][mx.array(tones)] + w['voices.weight'][0]
        hidden = self.stack('encoder', x, c.encoder_layers)
        d = self.norm('duration.norm1', nn.gelu(self.conv('duration.conv1', hidden)))
        d = np.array(self.linear('duration.out', self.norm('duration.norm2', nn.gelu(self.conv('duration.conv2', d)))))
        frames = np.maximum(np.round(np.expm1(np.clip(d[:, 0], 0, math.log1p(400))) / speed), 1).astype(np.int64)
        durations = np.where(self.phones[ids] | (d[:, 1] > 0), frames, 0)
        total = int(durations.sum())
        if total < 1:
            raise ValueError('utterance has no frames')
        if total > c.max_frames:
            raise UtteranceTooLong('utterance exceeds max_frames; split the input')
        # repeat token states by duration and add each frame's position inside its token
        index = np.repeat(np.arange(len(ids)), durations)
        owned = durations[index].astype(np.float32)
        relative = (np.arange(total) - (np.cumsum(durations) - durations)[index] + 0.5).astype(np.float32) / owned
        position = mx.array(np.stack((relative, 1 - relative, np.log1p(owned) / 4), axis=-1))
        x = hidden[mx.array(index)] + self.linear('frame_position', position) + w['frame_voices.weight'][0]
        prosody_hidden = self.stack('prosody_stack', x, c.prosody_layers)
        prosody = self.linear('prosody_head', prosody_hidden)
        voicing = mx.where(mx.array(self.vowels[ids][index]), mx.maximum(prosody[:, 1], 2.0), prosody[:, 1])  # vowels stay voiced
        condition = mx.stack((mx.clip(prosody[:, 0], -2.0, 1.5), (voicing > 0).astype(mx.float32),
                              mx.clip(prosody[:, 2], -4.5, 3.0)), axis=-1)
        acoustic = self.stack('acoustic_stack', prosody_hidden + self.linear('prosody_projection', condition), c.acoustic_layers)
        f0 = mx.clip(c.pitch_reference_hz * mx.exp(prosody[:, 0]), c.f0_min, c.f0_max)

        # source-filter head: harmonic envelope interpolated between frames, noise envelope held, one gain per sub-frame
        steps, split = c.hop // c.synth_hop, c.cep_causal + c.cep_anti
        h = self.linear('vocoder.harmonic', acoustic)
        sub = np.minimum(np.arange(steps * total + 3), steps * total - 1)
        here, following = mx.array(sub // steps), mx.array(np.minimum((sub + 1) // steps, total - 1))
        envelope = 0.5 * (h[here, :split] + h[following, :split]) * self.harmonic_lifter
        gain = h[:, split:].reshape(-1)[mx.array(sub)]
        harmonic_response = response(mx.concatenate((
            envelope[:, :1] + gain[:, None], envelope[:, 1:c.cep_causal],
            mx.zeros((len(sub), c.synth_fft - split)), envelope[:, c.cep_causal:][:, ::-1]), axis=1))
        steps = c.hop // c.noise_hop
        n = self.linear('vocoder.noise', acoustic)
        sub = np.minimum(np.arange(steps * total + 3), steps * total - 1)
        envelope = n[mx.array(sub // steps), :c.noise_cep] * self.noise_lifter
        gain = n[:, c.noise_cep:].reshape(-1)[mx.array(sub)]
        noise_response = response(mx.concatenate((
            envelope[:, :1] + gain[:, None], envelope[:, 1:], mx.zeros((len(sub), c.noise_fft - c.noise_cep))), axis=1))
        mx.eval(f0)
        mx.async_eval(harmonic_response, noise_response)  # the GPU works on these while numpy makes the pulses
        pulses = mx.array(pulse_train(np.array(f0), c.sample_rate, c.hop, c.harmonic_limit))
        noise = mx.random.normal((total * c.hop,), key=mx.random.key(seed))
        return np.array(shape(pulses, harmonic_response, c.synth_fft, self.synth_window)
                        + shape(noise, noise_response, c.noise_fft, self.noise_window))


if __name__ == '__main__':
    mx.save_safetensors(sys.argv[2], *read(sys.argv[1]))
