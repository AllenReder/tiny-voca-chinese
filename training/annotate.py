"""Step 3: tokens, durations and acoustic features for every teacher clip.

    python -m training.annotate --manifests data/audio/manifest.*.jsonl --out data/ann

1. Paraformer-zh transcribes each clip with per-character timestamps -> <out>/asr.jsonl (resumable).
2. For each clip: front-end tokens of the text, a duration for every token, features (training/features.py)
   -> <out>/features/*.pt, <out>/train.jsonl, <out>/validation.jsonl, <out>/rejected.jsonl, <out>/summary.json.

Durations: character spans come from the Paraformer timestamps, mapped onto the text with a sequence alignment (the
approach and parts of the code are from blue-buff/tiny-voca-zh, Apache-2.0). A gap of 75 ms or more between two
characters goes to the punctuation or word-boundary token there, a shorter one to the previous character. Inside a
syllable the initial gets a fixed share (stops, nasals, l, r: 25%; fricatives and affricates: 40%), then the
boundary after a voiceless initial is moved to the nearest voicing onset within 6 frames.

A clip is rejected when the toned-pinyin edit distance between transcript and text is above 5% of the syllables
(any error for a text under 20 syllables), fewer than 90% of the characters can be matched, a phone is longer than
60 frames, or the speaking rate is outside 3-30 phones per second.
"""
import argparse
import difflib
import glob
import hashlib
import json
import os
import random
import string
from collections import Counter

import numpy as np

from tiny_voca_chinese._vendor.tiny_voca.config import Config
from tiny_voca_chinese.frontend import CJK, Frontend
from tiny_voca_chinese.symbols import INITIALS, PHONES, SYMBOL_TO_ID, VOICELESS

FPS = 24000 / 256
STOPS_NASALS = frozenset(('b', 'p', 'd', 't', 'g', 'k', 'm', 'n', 'l', 'r'))
PHONE_SET = frozenset(PHONES)


def load_rows(patterns):
    rows, seen = [], set()
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            for line in open(path, encoding='utf-8'):
                if line.strip():
                    r = json.loads(line)
                    if r['id'] not in seen:
                        seen.add(r['id'])
                        rows.append(r)
    return rows


def transcribe(rows, out, model_name):
    from funasr import AutoModel
    path = os.path.join(out, 'asr.jsonl')
    done = {json.loads(line)['id'] for line in open(path, encoding='utf-8')} if os.path.exists(path) else set()
    todo = [r for r in rows if r['id'] not in done]
    if not todo:
        return
    model = AutoModel(model=model_name, disable_update=True, log_level='ERROR')
    with open(path, 'a', encoding='utf-8') as f:
        for i, r in enumerate(todo):
            res = model.generate(input=r['wav'], batch_size_s=300, disable_pbar=True)[0]
            f.write(json.dumps(dict(id=r['id'], hyp=res['text'], ts=res.get('timestamp', [])), ensure_ascii=False) + '\n')
            if i % 1000 == 0:
                print('asr', i, len(todo), flush=True)


def cer(hyp, ref):
    from jiwer import compute_measures
    from zhon.hanzi import punctuation
    for x in punctuation + string.punctuation:
        hyp, ref = hyp.replace(x, ''), ref.replace(x, '')
    ref, hyp = ref.replace(' ', ''), hyp.replace(' ', '')
    if not ref:
        return 1.0
    m = compute_measures(' '.join(ref), ' '.join(hyp)) if hyp else None
    return 1.0 if m is None else (m['substitutions'] + m['deletions'] + m['insertions']) / len(ref)


def pinyin_errors(hyp, ref):
    """Edit distance between the toned pinyin of transcript and text (pypinyin, default dictionary): homophone
    substitutions by the ASR (她/他, 考/烤) do not count, wrong syllables do."""
    from pypinyin import lazy_pinyin, Style
    keep = lambda t: ''.join(ch for ch in t if CJK.match(ch))
    a = lazy_pinyin(keep(hyp), style=Style.TONE3, neutral_tone_with_five=True)
    b = lazy_pinyin(keep(ref), style=Style.TONE3, neutral_tone_with_five=True)
    sm = difflib.SequenceMatcher(a=b, b=a, autojunk=False)
    errs = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != 'equal')
    return errs, len(b)


def char_spans(ref_chars, hyp_text, ts):
    """Map reference characters to (start_ms, end_ms) via the ASR characters and their timestamps."""
    toks = hyp_text.split()
    if len(toks) != len(ts):
        toks = [c for c in hyp_text.replace(' ', '')]
    asr_chars, asr_ts = [], []
    for tok, (s, e) in zip(toks, ts):
        step = (e - s) / max(1, len(tok))
        for k, ch in enumerate(tok):
            asr_chars.append(ch); asr_ts.append((s + k * step, s + (k + 1) * step))
    # match on toneless pinyin so ASR homophone substitutions (她/他) still anchor their timestamps
    from pypinyin import lazy_pinyin
    key = lambda cs: [lazy_pinyin(c)[0] if CJK.match(c) else c for c in cs]
    sm = difflib.SequenceMatcher(a=key(ref_chars), b=key(asr_chars), autojunk=False)
    spans, matched = [None] * len(ref_chars), 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for k in range(i2 - i1):
                spans[i1 + k] = asr_ts[j1 + k]; matched += 1
    for i in range(len(ref_chars)):
        if spans[i] is None:
            prev = next((spans[j] for j in range(i - 1, -1, -1) if spans[j]), None)
            nxt = next((spans[j] for j in range(i + 1, len(ref_chars)) if spans[j]), None)
            if prev and nxt:
                spans[i] = (prev[1], max(prev[1], nxt[0]))
            elif prev:
                spans[i] = (prev[1], prev[1] + 120)
            elif nxt:
                spans[i] = (max(0, nxt[0] - 120), nxt[0])
    return spans, matched / max(1, len(ref_chars))


def durations(symbols, tones, owner, char_ms, total, voiced):
    """symbols / tones / owner from the front end (no <bos>/<eos>); char_ms: {char index: (start_ms, end_ms)};
    total: frames of the clip; voiced: per-frame voicing. Returns symbols and tones with <bos>/<eos>, and frames."""
    # character frame spans, with sub-pause gaps folded into the previous character
    chars = sorted(char_ms)
    fr = {c: [char_ms[c][0] / 1000 * FPS, char_ms[c][1] / 1000 * FPS] for c in chars}
    for a, b in zip(chars, chars[1:]):
        gap = fr[b][0] - fr[a][1]
        if gap < 0:  # overlap: meet in the middle
            m = (fr[a][1] + fr[b][0]) / 2
            fr[a][1] = fr[b][0] = max(m, fr[a][0])
        elif gap < 0.075 * FPS:  # no pause: the previous character runs until the next one starts
            fr[a][1] = fr[b][0]
    seq = []  # (symbol, tone, start, end)
    first = fr[chars[0]][0] if chars else 0.0
    seq.append(['<bos>', 0, 0.0, first])
    cursor = first
    by_char = {}
    for k, o in enumerate(owner):
        if o is not None:
            by_char.setdefault(o, []).append(k)
    pending = []
    k = 0
    while k < len(symbols):
        o = owner[k]
        if o is None:
            pending.append(k); k += 1
            continue
        ks = by_char[o]
        s_f, e_f = fr[o]
        e_f = max(e_f, s_f)
        if pending:
            for j, pk in enumerate(pending):
                seq.append([symbols[pk], 0, cursor if j == 0 else s_f, s_f])
            pending = []
        elif seq and s_f > cursor:  # small gap without a token: give it to the previous token
            seq[-1][3] = s_f
        # one character may own several syllables (letters read as words); split evenly per syllable
        pieces, cur = [], []
        for kk in ks:
            cur.append(kk)
            if symbols[kk] not in INITIALS:
                pieces.append(cur); cur = []
        if cur:
            pieces.append(cur)
        step = (e_f - s_f) / max(1, len(pieces))
        for pi, piece in enumerate(pieces):
            a, b = s_f + pi * step, s_f + (pi + 1) * step
            if len(piece) == 2:
                share = 0.25 if symbols[piece[0]] in STOPS_NASALS else 0.40
                cut = a + share * (b - a)
                seq.append([symbols[piece[0]], tones[piece[0]], a, cut])
                seq.append([symbols[piece[1]], tones[piece[1]], cut, b])
            else:
                seq.append([symbols[piece[0]], tones[piece[0]], a, b])
        cursor = e_f
        k = ks[-1] + 1
    for pk in pending:
        seq.append([symbols[pk], 0, cursor, cursor])
    seq.append(['<eos>', 0, cursor, float(total)])
    # whole frames that sum to the clip length; every phone gets at least one
    floats = [max(0.0, e - s) for _, _, s, e in seq]
    d = [int(x) for x in floats]
    rest = total - sum(d)
    order = sorted(range(len(seq)), key=lambda i: -(floats[i] - d[i]))
    i = 0
    while rest > 0:
        d[order[i % len(order)]] += 1; rest -= 1; i += 1
    while rest < 0:
        j = max(range(len(seq)), key=lambda q: d[q]); d[j] -= 1; rest += 1
    for j, (s, _, _, _) in enumerate(seq):
        if s in PHONE_SET and d[j] < 1:
            donor = max(range(len(seq)), key=lambda q: d[q])
            if d[donor] > 1:
                d[donor] -= 1; d[j] = 1
    # move voiceless initial -> final boundaries to the nearest voicing onset
    ends = np.cumsum(d)
    for j in range(len(seq) - 1):
        if seq[j][0] in VOICELESS and d[j] > 0 and d[j + 1] > 0:
            b = int(ends[j]); best = None
            for sh in range(-6, 7):
                f = b + sh
                if 0 < f < len(voiced) and not voiced[f - 1] and voiced[f]:
                    if best is None or abs(sh) < abs(best):
                        best = sh
            if best and d[j] + best >= 1 and d[j + 1] - best >= 1:
                d[j] += best; d[j + 1] -= best; ends[j] += best
    return [s for s, _, _, _ in seq], [t for _, t, _, _ in seq], d


_frontend = None


def build_one(args):
    """One clip -> (manifest row, None) or (None, reason for rejecting it)."""
    global _frontend
    r, asr, feat_dir, cfg_dict = args
    import soundfile as sf
    import torch
    from .features import extract
    c = Config.from_dict(cfg_dict)
    if _frontend is None:
        _frontend = Frontend(normalize=False)  # the texts were normalised in step 1
    try:
        text = r['text']
        pe, pn = pinyin_errors(asr['hyp'], text)
        if pe > int(0.05 * pn):
            return None, dict(id=r['id'], reason=f'pinyin {pe}/{pn}')
        wave, sr = sf.read(r['wav'], dtype='float32')
        if sr != c.sample_rate:
            return None, dict(id=r['id'], reason=f'sr {sr}')
        frames = int(np.ceil(len(wave) / c.hop))
        if not 32 <= frames <= c.max_frames:
            return None, dict(id=r['id'], reason='duration')
        g = _frontend(text)
        ref_idx = [i for i, ch in enumerate(text) if CJK.match(ch)]
        spans, ratio = char_spans([text[i] for i in ref_idx], asr['hyp'], asr['ts'])
        if ratio < 0.9 or any(s is None for s in spans):
            return None, dict(id=r['id'], reason=f'match {ratio:.2f}')
        char_ms = dict(zip(ref_idx, spans))
        for i in ref_idx:  # merged erhua: 儿 has no syllable of its own; its time goes to the previous character
            if g['pinyin'][i] is None and i - 1 in char_ms:
                char_ms[i - 1] = (char_ms[i - 1][0], char_ms[i][1])
                del char_ms[i]
        owners = {o for o in g['owners'] if o is not None}
        char_ms = {i: s for i, s in char_ms.items() if i in owners}
        sample = extract(wave, c)
        voiced = sample['prosody'][:, 1].numpy() > 0.5
        sym, ton, dur = durations(g['symbols'], g['tones'], g['owners'], char_ms, frames, voiced)
        if sum(dur) != frames:
            return None, dict(id=r['id'], reason='sum')
        phone_d = [x for s, x in zip(sym, dur) if s in PHONE_SET]
        rate = len(phone_d) / max((frames - dur[0] - dur[-1]) / FPS, 1e-3)  # without leading / trailing silence
        if max(phone_d) > 60 or not 3 <= rate <= 30:
            return None, dict(id=r['id'], reason='qc')
        name = hashlib.sha256(r['id'].encode()).hexdigest() + '.pt'
        torch.save(sample, os.path.join(feat_dir, name))
        return dict(id=r['id'], speaker=c.speakers[0], text=text, text_hash=hashlib.sha256(text.strip().encode()).hexdigest(),
                    wav=r['wav'], path=name, frames=frames, symbols=' '.join(sym), tokens=[SYMBOL_TO_ID[s] for s in sym], stress=ton,
                    durations=[int(x) for x in dur], pinyin=[p for p in g['pinyin'] if p], acoustic=c.acoustic_fingerprint,
                    qc=dict(cer=round(cer(asr['hyp'], text), 4), pinyin_err=pe, match=round(ratio, 4), rate=round(rate, 2))), None
    except Exception as ex:
        return None, dict(id=r['id'], reason=f'{type(ex).__name__}: {ex}')


def build(rows, out, workers, config, val_frac):
    from multiprocessing import Pool
    asr = {}
    for line in open(os.path.join(out, 'asr.jsonl'), encoding='utf-8'):
        x = json.loads(line)
        asr[x['id']] = x
    feat_dir = os.path.join(out, 'features')
    os.makedirs(feat_dir, exist_ok=True)
    jobs = [(r, asr[r['id']], feat_dir, config.to_dict()) for r in rows if r['id'] in asr]
    acc, rej = [], []
    with Pool(workers) as pool:
        for i, (ok, bad) in enumerate(pool.imap_unordered(build_one, jobs, chunksize=8)):
            (acc if ok else rej).append(ok or bad)
            if i % 2000 == 0:
                print('build', i, len(jobs), flush=True)
    rng = random.Random(0)
    acc.sort(key=lambda x: x['id'])
    val = {x['id'] for x in acc if rng.random() < val_frac}
    for split in ('train', 'validation'):
        with open(os.path.join(out, split + '.jsonl'), 'w', encoding='utf-8') as f:
            for x in acc:
                if (x['id'] in val) == (split == 'validation'):
                    f.write(json.dumps(x, ensure_ascii=False) + '\n')
    with open(os.path.join(out, 'rejected.jsonl'), 'w', encoding='utf-8') as f:
        for x in rej:
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    summary = dict(accepted=len(acc), rejected=len(rej), reasons=dict(Counter(x['reason'].split(' ')[0] for x in rej)),
                   hours=round(sum(x['frames'] for x in acc) / FPS / 3600, 2), validation=len(val))
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifests', nargs='+', required=True, help='manifest files written by training.teacher')
    ap.add_argument('--out', required=True)
    ap.add_argument('--asr-model', default='paraformer-zh', help='FunASR model name or local directory')
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--config', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json'))
    ap.add_argument('--val-frac', type=float, default=0.02)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = load_rows(a.manifests)
    print('clips', len(rows), flush=True)
    transcribe(rows, a.out, a.asr_model)
    build(rows, a.out, a.workers, Config.from_dict(json.load(open(a.config))), a.val_frac)


if __name__ == '__main__':
    main()
