"""Step 2: the teacher (Qwen3-TTS 1.7B CustomVoice, one preset voice) reads the texts.

    python -m training.teacher --texts data/texts.jsonl --out data/audio

Writes <out>/wavs/<id>.wav (24 kHz) and <out>/manifest.<shard>.jsonl. Existing wavs are skipped, so an interrupted
run can be restarted. With several GPUs, run one process per GPU with --shard K --nshards N.
"""
import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--texts', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice', help='Hugging Face id or local directory')
    ap.add_argument('--speaker', default='Serena', help='preset voice of the teacher')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--limit', type=int, default=0, help='only the first N texts (for a trial run)')
    a = ap.parse_args()
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    rows = [json.loads(line) for line in open(a.texts, encoding='utf-8')]
    rows = [r for i, r in enumerate(rows) if i % a.nshards == a.shard]
    if a.limit:
        rows = rows[:a.limit]
    os.makedirs(os.path.join(a.out, 'wavs'), exist_ok=True)
    todo = [r for r in rows if not os.path.exists(os.path.join(a.out, 'wavs', r['id'] + '.wav'))]
    todo.sort(key=lambda r: len(r['text']))  # similar lengths in a batch
    print('texts', len(rows), 'to do', len(todo), flush=True)
    model = Qwen3TTSModel.from_pretrained(a.model, device_map=a.device, attn_implementation='sdpa',
                                          dtype=torch.bfloat16 if a.device.startswith('cuda') else torch.float32)
    t0, audio = time.time(), 0.0
    with open(os.path.join(a.out, f'manifest.{a.shard}.jsonl'), 'a', encoding='utf-8') as manifest:
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            torch.manual_seed(a.seed + i)
            wavs, sr = model.generate_custom_voice(text=[r['text'] for r in chunk], language=['Chinese'] * len(chunk),
                                                   speaker=[a.speaker] * len(chunk))
            for r, w in zip(chunk, wavs):
                path = os.path.join(a.out, 'wavs', r['id'] + '.wav')
                sf.write(path, w, sr)
                audio += len(w) / sr
                manifest.write(json.dumps(dict(r, wav=os.path.abspath(path), seconds=round(len(w) / sr, 3)),
                                          ensure_ascii=False) + '\n')
            manifest.flush()
            print(f'{i + len(chunk)}/{len(todo)}  audio {audio / 3600:.2f} h  wall {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
