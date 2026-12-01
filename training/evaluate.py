"""Evaluation: intelligibility (Seed-TTS-eval CER) and speed.

    python -m training.evaluate cer   --meta seedtts_testset/zh/meta.lst --out eval/test-zh [--model runs/zh5m/model.pt]
    python -m training.evaluate speed --meta seedtts_testset/zh/meta.lst [--threads 1] [--n 100] [--device mlx]

cer    synthesises every text of the list into <out>/wavs/<id>.wav (existing files are kept, so audio from any other
       system can be scored by putting it there), then follows the official Seed-TTS-eval scripts: Paraformer-zh
       transcript converted to simplified Chinese, punctuation removed, character edits by jiwer. The reported
       number is the mean of the per-utterance error rates; a 95% interval comes from a bootstrap over utterances.
speed  real-time factor (synthesis time / audio duration), one sentence at a time, front end included.

A list line is "id|...|...|text" (Seed-TTS-eval) or "id|text".
"""
import argparse
import json
import os
import random
import resource
import string
import sys
import time


def read_meta(path):
    out = []
    for line in open(path, encoding='utf-8'):
        f = line.rstrip('\n').split('|')
        if len(f) >= 4:
            out.append((f[0], f[3]))
        elif len(f) == 2:
            out.append((f[0], f[1]))
    return out


def utterance_cer(hypo, truth):
    from jiwer import compute_measures
    from zhon.hanzi import punctuation
    for x in punctuation + string.punctuation:
        if x != "'":
            truth, hypo = truth.replace(x, ''), hypo.replace(x, '')
    truth, hypo = ' '.join(truth.replace('  ', ' ')), ' '.join(hypo.replace('  ', ' '))
    m = compute_measures(truth, hypo)
    return dict(cer=m['wer'], edits=m['substitutions'] + m['deletions'] + m['insertions'], n=len(truth.split(' ')))


def cer(a):
    import soundfile as sf
    import zhconv
    from funasr import AutoModel
    meta = read_meta(a.meta)
    wavs = os.path.join(a.out, 'wavs')
    os.makedirs(wavs, exist_ok=True)
    todo = [(u, t) for u, t in meta if not os.path.exists(os.path.join(wavs, u + '.wav'))]
    if todo:
        from tiny_voca_chinese import TTS
        tts = TTS(a.model)
        for u, text in todo:
            sf.write(os.path.join(wavs, u + '.wav'), tts(text), tts.sample_rate)
    asr = AutoModel(model=a.asr_model, disable_update=True, log_level='ERROR')
    rows = []
    with open(os.path.join(a.out, 'cer.jsonl'), 'w', encoding='utf-8') as f:
        for u, text in meta:
            hyp = zhconv.convert(asr.generate(input=os.path.join(wavs, u + '.wav'), batch_size_s=300, disable_pbar=True)[0]['text'], 'zh-cn')
            rows.append(dict(id=u, ref=text, hyp=hyp, **utterance_cer(hyp, text)))
            f.write(json.dumps(rows[-1], ensure_ascii=False) + '\n')
    rng = random.Random(0)
    boot = sorted(sum(rows[rng.randrange(len(rows))]['cer'] for _ in rows) / len(rows) for _ in range(1000))
    summary = dict(n=len(rows), cer=100 * sum(r['cer'] for r in rows) / len(rows), ci95=[100 * boot[25], 100 * boot[974]],
                   cer_pooled=100 * sum(r['edits'] for r in rows) / sum(r['n'] for r in rows))
    json.dump(summary, open(os.path.join(a.out, 'cer.json'), 'w'), indent=1)
    print(json.dumps(summary))


def speed(a):
    if a.device != 'mlx':
        os.environ['OMP_NUM_THREADS'] = str(a.threads)
        import torch
        torch.set_num_threads(a.threads)
    from tiny_voca_chinese import TTS
    t0 = time.time()
    tts = TTS(a.model, a.device)
    load = time.time() - t0
    texts = [t for _, t in read_meta(a.meta)][:a.n + 5]
    t0 = time.time()
    tts(texts[0])
    first = time.time() - t0
    for t in texts[1:5]:  # warm-up
        tts(t)
    times, audio, frontend = [], [], 0.0
    for t in texts[5:]:
        t0 = time.time()
        tts.frontend(t)
        frontend += time.time() - t0
        t0 = time.time()
        wave = tts(t)
        times.append(time.time() - t0)
        audio.append(len(wave) / tts.sample_rate)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == 'darwin' else 1024)
    order = sorted(times)
    print(json.dumps(dict(device=a.device, threads=a.threads, sentences=len(times), audio_seconds=round(sum(audio), 1),
                          rtf=round(sum(times) / sum(audio), 4), times_real_time=round(sum(audio) / sum(times), 1),
                          median_ms=round(1000 * order[len(order) // 2], 1), p95_ms=round(1000 * order[int(0.95 * len(order))], 1),
                          frontend_share=round(frontend / sum(times), 3), load_seconds=round(load, 2),
                          first_sentence_seconds=round(first, 2), peak_memory_mb=round(peak))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['cer', 'speed'])
    ap.add_argument('--meta', required=True, help='list of texts')
    ap.add_argument('--model', help='checkpoint (default: the released model)')
    ap.add_argument('--out', help='directory for audio and results (cer)')
    ap.add_argument('--asr-model', default='paraformer-zh', help='FunASR model name or local directory (cer)')
    ap.add_argument('--threads', type=int, default=1, help='CPU threads (speed)')
    ap.add_argument('--n', type=int, default=100, help='sentences to time (speed)')
    ap.add_argument('--device', default='cpu', help='cpu, or mlx on Apple silicon (speed)')
    a = ap.parse_args()
    cer(a) if a.command == 'cer' else speed(a)


if __name__ == '__main__':
    main()
