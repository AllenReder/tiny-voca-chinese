"""Command line.

    tiny-voca-chinese "今天天气不错，我们出去走走吧。" -o out.wav
    tiny-voca-chinese -f texts.txt -d out/        # one utterance per line: "text" or "id<TAB>text"
"""
import argparse
import os
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser(prog='tiny-voca-chinese', description='Mandarin text to speech (24 kHz, one female voice)')
    ap.add_argument('text', nargs='?', help='text to read')
    ap.add_argument('-o', '--output', default='out.wav', help='output wav for TEXT (default: out.wav)')
    ap.add_argument('-f', '--file', help='UTF-8 file, one utterance per line ("text" or "id<TAB>text")')
    ap.add_argument('-d', '--outdir', default='out', help='output directory for --file (default: out/)')
    ap.add_argument('--model', help='checkpoint (default: the released model, downloaded on first use)')
    ap.add_argument('--speed', type=float, default=1.0, help='speaking rate, 0.25-4 (default 1)')
    ap.add_argument('--threads', type=int, help='CPU threads for PyTorch')
    ap.add_argument('--device', default='cpu', help='PyTorch device (default: cpu), or mlx on Apple silicon')
    ap.add_argument('--tokens', action='store_true', help='print the normalised text and the pinyin')
    a = ap.parse_args(argv)
    if (a.text is None) == (a.file is None):
        ap.error('give either TEXT or --file')

    import soundfile as sf
    from .tts import TTS
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    tts = TTS(a.model, a.device)

    if a.text is not None:
        jobs = [(a.output, a.text)]
    else:
        os.makedirs(a.outdir, exist_ok=True)
        jobs = []
        with open(a.file, encoding='utf-8') as f:
            for k, line in enumerate(f, 1):
                line = line.rstrip('\n')
                if not line.strip():
                    continue
                uid, text = line.split('\t', 1) if '\t' in line else (f'{k:05d}', line)
                jobs.append((os.path.join(a.outdir, uid + '.wav'), text))

    total_audio = total_time = 0.0
    for path, text in jobs:
        if a.tokens:
            fe = tts.frontend(text)
            print(fe['text'], ' '.join(p for p in fe['pinyin'] if p), sep='\n', file=sys.stderr)
        t0 = time.time()
        wave = tts.synthesize(text, speed=a.speed)
        total_time += time.time() - t0
        total_audio += len(wave) / tts.sample_rate
        sf.write(path, wave, tts.sample_rate)
    print(f'{len(jobs)} file(s), {total_audio:.1f} s of audio in {total_time:.2f} s '
          f'({total_audio / max(total_time, 1e-9):.0f}x real time)', file=sys.stderr)


if __name__ == '__main__':
    main()
