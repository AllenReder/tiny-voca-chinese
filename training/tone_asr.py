"""Step 4: a tone-aware pinyin recogniser, used to drop clips the teacher did not read as labelled.

    python -m training.tone_asr train  --aishell3 AISHELL-3 --out runs/tone_asr
    python -m training.tone_asr filter --model runs/tone_asr --data data/ann
    python -m training.tone_asr score  --model runs/tone_asr --wavs DIR --refs refs.jsonl

train   CTC fine-tuning of chinese-hubert-base on the AISHELL-3 recordings and their toned pinyin. Output units are
        initials and toned finals ('zh', 'uang4'). Validation: 500 utterances of the AISHELL-3 test speakers.
filter  recognises every clip of <data>/{train,validation}.jsonl and keeps a clip only if all initials and finals
        agree with the front-end labels and at most --max-tone-errors tones differ. The unfiltered manifests are
        kept as *.unfiltered.jsonl; per-clip results go to <data>/pron.jsonl.
score   pronunciation error rate of synthesised speech: refs.jsonl has one {"id", "pinyin": "ka3 er3 ..."} per line
        (syllables as read, tone digits 1-5), the audio is <wavs>/<id>.wav. The README number uses the BZNSYP
        sentences listed in training/bznsyp_test_ids.txt.
"""
import argparse
import json
import os
import random
import shutil
import time

from tiny_voca_chinese import symbols as S
from tiny_voca_chinese.frontend import norm_pinyin

VOCAB = ['<pad>'] + list(S.INITIALS) + [f + str(t) for f in S.FINALS for t in range(1, 6)]
TOK = {t: i for i, t in enumerate(VOCAB)}


def units(syllables):
    """Syllables -> [(initial or '', final, tone)]."""
    out = []
    for s in syllables:
        try:
            i, f, t = S.split_syllable(norm_pinyin(s))
        except ValueError:
            continue
        out.append((i or '', f, t))
    return out


def to_tokens(us):
    seq = []
    for i, f, t in us:
        if i:
            seq.append(TOK[i])
        seq.append(TOK[f + str(t)])
    return seq


def from_tokens(ids):
    us, pend = [], None
    for k in ids:
        tok = VOCAB[k]
        if tok in S.INITIALS:
            pend = tok
        else:
            us.append((pend or '', tok[:-1], int(tok[-1])))
            pend = None
    return us


def lev(a, b, eq):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (not eq(a[i - 1], b[j - 1])))
            prev = cur
    return d[len(b)]


def score(hyp, ref):
    """Toned syllable edits, toneless syllable edits, reference length."""
    return lev(hyp, ref, lambda x, y: x == y), lev(hyp, ref, lambda x, y: x[:2] == y[:2]), len(ref)


def greedy(logits, lengths):
    out = []
    for seq, n in zip(logits.argmax(-1).tolist(), lengths):
        prev, s = None, []
        for k in seq[:n]:
            if k != prev and k != 0:
                s.append(k)
            prev = k
        out.append(s)
    return out


def load_wave(path):
    """-> 16 kHz mono waveform, zero mean and unit variance."""
    import soundfile as sf
    import torch
    import torchaudio
    w, sr = sf.read(path, dtype='float32')
    if w.ndim > 1:
        w = w.mean(1)
    w = torch.from_numpy(w)
    if sr != 16000:
        w = torchaudio.functional.resample(w, sr, 16000)
    return (w - w.mean()) / (w.std() + 1e-6)


class Recogniser:
    def __init__(self, model, device):
        from transformers import HubertForCTC
        self.model, self.device = HubertForCTC.from_pretrained(model).to(device).eval(), device

    def __call__(self, path):
        import torch
        with torch.no_grad():
            logits = self.model(load_wave(path)[None].to(self.device)).logits.float()
        return from_tokens(greedy(logits, [logits.shape[1]])[0])


def read_aishell3(root, split):
    rows = []
    for line in open(os.path.join(root, split, 'content.txt'), encoding='utf-8'):
        utt, _, rest = line.rstrip('\n').partition('\t')
        tok = rest.split()
        us = units(tok[1::2])
        if len(tok) % 2 == 0 and us and len(us) == len(tok) // 2:
            rows.append(dict(wav=os.path.join(root, split, 'wav', utt[:7], utt), units=us))
    return rows


class Data:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch
        return load_wave(self.rows[i]['wav']), torch.tensor(to_tokens(self.rows[i]['units']), dtype=torch.long)


def collate(batch):
    import torch
    ws, ys = zip(*batch)
    W = torch.zeros(len(ws), max(len(w) for w in ws))
    att = torch.zeros_like(W, dtype=torch.long)
    for i, w in enumerate(ws):
        W[i, :len(w)] = w; att[i, :len(w)] = 1
    Y = torch.full((len(ys), max(len(y) for y in ys)), -100, dtype=torch.long)
    for i, y in enumerate(ys):
        Y[i, :len(y)] = y
    return W, att, Y


def train(a):
    import torch
    from torch.utils.data import DataLoader
    from transformers import HubertForCTC
    torch.manual_seed(0); random.seed(0)
    tr, te = read_aishell3(a.aishell3, 'train'), read_aishell3(a.aishell3, 'test')
    random.Random(0).shuffle(te)
    va = te[:500]
    print('train', len(tr), 'validation', len(va), 'units', len(VOCAB), flush=True)
    model = HubertForCTC.from_pretrained(a.base, vocab_size=len(VOCAB), pad_token_id=0, ctc_loss_reduction='mean',
                                         ctc_zero_infinity=True, mask_time_prob=0.05, layerdrop=0.05)
    model.freeze_feature_encoder()
    model.to(a.device).train()
    # the randomly initialised CTC head needs a much larger learning rate than the pretrained encoder
    head = [p for n, p in model.named_parameters() if n.startswith('lm_head')]
    body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('lm_head')]
    opt = torch.optim.AdamW([dict(params=body, lr=a.lr), dict(params=head, lr=a.lr * 20)], lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 1000) * max(0.02, 1 - s / a.steps))
    dl = DataLoader(Data(tr), batch_size=a.batch, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True,
                    persistent_workers=a.workers > 0)
    vdl = DataLoader(Data(va), batch_size=32, num_workers=a.workers, collate_fn=collate)
    os.makedirs(a.out, exist_ok=True)
    amp = a.device.startswith('cuda')
    step, t0, best = 0, time.time(), 1e9
    while step < a.steps:
        for W, att, Y in dl:
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                loss = model(W.to(a.device), labels=Y.to(a.device)).loss  # zero padding, no attention mask (group-norm HuBERT)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f'step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                model.eval()
                e = et = n = 0
                with torch.no_grad():
                    for W2, att2, Y2 in vdl:
                        logits = model(W2.to(a.device)).logits.float()
                        lens = model._get_feat_extract_output_lengths(att2.sum(1)).tolist()
                        for h, y in zip(greedy(logits, lens), Y2.tolist()):
                            a1, b1, c1 = score(from_tokens(h), from_tokens([k for k in y if k >= 0]))
                            e += a1; et += b1; n += c1
                print(f'step {step} validation: toned syllable errors {100 * e / n:.2f}%, toneless {100 * et / n:.2f}%', flush=True)
                if e / n < best:
                    best = e / n
                    model.save_pretrained(a.out)
                    json.dump(dict(step=step, toned=e / n, toneless=et / n, vocab=VOCAB),
                              open(os.path.join(a.out, 'tone_asr.json'), 'w'), indent=1)
                model.train()
            if step >= a.steps:
                break


def filter_clips(a):
    rec = Recogniser(a.model, a.device)
    manifests = {}
    for split in ('train', 'validation'):
        path, full = os.path.join(a.data, split + '.jsonl'), os.path.join(a.data, split + '.unfiltered.jsonl')
        if not os.path.exists(full):
            shutil.copy(path, full)
        manifests[split] = [json.loads(line) for line in open(full, encoding='utf-8')]
    total = sum(len(rows) for rows in manifests.values())
    check, E, ET, N = {}, 0, 0, 0
    with open(os.path.join(a.data, 'pron.jsonl'), 'w', encoding='utf-8') as f:
        for rows in manifests.values():
            for r in rows:
                e, et, n = score(rec(r['wav']), units(r['pinyin']))
                E += e; ET += et; N += n
                check[r['id']] = (e, et)
                f.write(json.dumps(dict(id=r['id'], toned=e, toneless=et, n=n)) + '\n')
                if len(check) % 2000 == 0:
                    print(len(check), total, f'toned {100 * E / N:.2f}% toneless {100 * ET / N:.2f}%', flush=True)
    stats = dict(toned=round(100 * E / N, 2), toneless=round(100 * ET / N, 2))
    for split, rows in manifests.items():
        keep = [r for r in rows if check[r['id']][1] == 0 and check[r['id']][0] <= a.max_tone_errors]
        with open(os.path.join(a.data, split + '.jsonl'), 'w', encoding='utf-8') as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        stats[split] = dict(before=len(rows), kept=len(keep), hours=round(sum(r['frames'] for r in keep) / 93.75 / 3600, 2))
    print(json.dumps(stats))


def score_wavs(a):
    rec = Recogniser(a.model, a.device)
    E = ET = N = 0
    refs = [json.loads(line) for line in open(a.refs, encoding='utf-8')]
    for r in refs:
        pinyin = r['pinyin'].split() if isinstance(r['pinyin'], str) else r['pinyin']
        e, et, n = score(rec(os.path.join(a.wavs, r['id'] + '.wav')), units(pinyin))
        E += e; ET += et; N += n
    print(json.dumps(dict(n=len(refs), syllables=N, toned=round(100 * E / N, 2), toneless=round(100 * ET / N, 2))))


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['train', 'filter', 'score'])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--model', help='trained recogniser (filter, score)')
    ap.add_argument('--aishell3', help='AISHELL-3 directory with train/ and test/ (train)')
    ap.add_argument('--out', help='output directory (train)')
    ap.add_argument('--base', default='TencentGameMate/chinese-hubert-base', help='pretrained encoder (train)')
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--data', help='directory written by training.annotate (filter)')
    ap.add_argument('--max-tone-errors', type=int, default=2)
    ap.add_argument('--wavs', help='directory of <id>.wav (score)')
    ap.add_argument('--refs', help='reference pinyin, JSON lines (score)')
    a = ap.parse_args()
    {'train': train, 'filter': filter_clips, 'score': score_wavs}[a.command](a)


if __name__ == '__main__':
    main()
