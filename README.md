# tiny-voca-chinese

English | [中文](README.zh.md)

A 4.5M-parameter Mandarin text-to-speech model with one fixed female voice, distilled from Qwen3-TTS 1.7B.
It runs on one CPU thread at 60–200× real time, with no GPU and no neural vocoder. The model file is 18 MB.

Samples: [weather](samples/weather.mp3) · [numbers](samples/speed.mp3) · [date](samples/date.mp3) ·
[polyphones](samples/polyphone.mp3)

## Usage

```bash
pip install git+https://github.com/AllenReder/tiny-voca-chinese     # Python ≥ 3.10, PyTorch ≥ 2.4
tiny-voca-chinese "今天天气不错，我们去公园走走吧。" -o out.wav
```

```python
from tiny_voca_chinese import TTS

tts = TTS()
wave = tts("这个模型只有四百五十万个参数。", speed=1.0)   # float32 numpy array, 24 kHz
```

The model is downloaded on first use from [Hugging Face](https://huggingface.co/AllenReder/tiny-voca-chinese) (or the
GitHub release) to `~/.cache/tiny-voca-chinese/`; `--model` / `TTS(model_path)` takes a local file instead.
Long text is cut at punctuation and synthesised in pieces. See `tiny-voca-chinese -h` for batch input and speed.

On Apple silicon, `pip install mlx` and add `--device mlx` / `TTS(device="mlx")` to run the same model on the GPU
with [MLX](https://github.com/ml-explore/mlx), about 3× faster.

## Model

<p align="center"><img src="docs/architecture.svg" width="720" alt="Model structure"></p>

A rule-based front end (text normalisation, pypinyin readings, tone sandhi, neutral tone, erhua) turns text into
initials and finals, each with a tone. The acoustic model ([tiny-voca](https://github.com/n4ze3m/tiny-voca)) predicts
durations, then pitch, voicing and energy, then the spectral envelopes of a source-filter synthesiser: a pulse train
and noise, filtered frame by frame.

## Results

| System | Parameters | test-zh CER ↓ | test-hard CER ↓ | Pronunciation errors ↓ | RTF ↓ |
|---|---|---|---|---|---|
| Human recordings | – | 1.25 | – | 4.21 | – |
| **tiny-voca-chinese** | **4.5M** | **2.00** | 7.63 | 9.60 | **0.017** |
| Qwen3-TTS 1.7B (teacher) | 1.7B | 1.64 | 12.67 | 10.88 | – |
| Matcha-TTS BZNSYP + Vocos | ~50M | 2.59 | 7.59 | 8.66 † | 0.094 |
| Kokoro v1.1-zh | 82M | 2.73 | 8.72 | 9.82 | 0.87 |
| tiny-voca-zh (blue-buff) | 4.5M | 3.33 | 15.00 | 13.25 | 0.017 |
| MeloTTS zh_en | – | 8.54 | 17.54 | 25.73 | 0.73 |

- **CER** (%): [Seed-TTS-eval](https://github.com/BytedanceSpeech/seed-tts-eval) protocol, test-zh (2,020 sentences)
  and test-hard (400). The 95% interval of our test-zh number is 1.83–2.18.
- **Pronunciation errors** (%): toned-syllable error rate on 1,000 BZNSYP sentences, measured with the recogniser of
  `training/tone_asr.py`; 4.21 is its error on the real recordings. The same recogniser filtered our training data,
  so this column favours our model. † Matcha was trained on these sentences.
- **RTF**: synthesis time / audio duration, one thread of an AMD EPYC 9654, front end included.

| Device | Threads | × real time | Median time per sentence | Peak memory |
|---|---|---|---|---|
| AMD EPYC 9654 | 1 | 58 | 68 ms | 740 MB |
| AMD EPYC 9654 | 4 | 70 | 58 ms | 750 MB |
| Apple M5 Pro | 1 | 200 | 20 ms | 430 MB |
| Apple M5 Pro | 4 | 97 | 42 ms | 430 MB |
| Apple M5 Pro GPU (MLX) | – | 660 | 6 ms | 320 MB |

Measured on 100 test-zh sentences, 4 s each on average. On Apple chips one thread is fastest: use `--threads 1`.

## Training

Run from a clone of this repository, on one GPU. Numbers in the comments are those of the released model.

```bash
pip install -e . -r training/requirements.txt

# 1. texts for the teacher: AISHELL-3 transcripts, Wikipedia sentences, number templates (38,750)
python -m training.texts --out data/texts.jsonl --aishell3 AISHELL-3/*/content.txt \
    --sentences wiki_sentences.txt --exclude seedtts_testset/zh/meta.lst seedtts_testset/zh/hardcase.lst
# 2. teacher speech: Qwen3-TTS 1.7B CustomVoice, speaker Serena (about 11 hours of speech per hour on an H200)
python -m training.teacher --texts data/texts.jsonl --out data/audio
# 3. tokens, durations from Paraformer-zh timestamps, acoustic features (32,857 clips pass the checks)
python -m training.annotate --manifests data/audio/manifest.*.jsonl --out data/ann
# 4. a tone-aware recogniser drops clips the teacher read differently from the labels (22,877 clips, 20.5 hours, remain)
python -m training.tone_asr train --aishell3 AISHELL-3 --out runs/tone_asr
python -m training.tone_asr filter --model runs/tone_asr --data data/ann
# 5. acoustic model: 104,000 steps, 4.0 hours on an H200
python -m training.train --data data/ann --output runs/zh5m

python -m training.evaluate cer --meta seedtts_testset/zh/meta.lst --out eval/test-zh --model runs/zh5m/model.pt
python -m training.evaluate speed --meta seedtts_testset/zh/meta.lst
```

The released checkpoint differs from this recipe: it was trained jointly with a second teacher voice (19.1 more
hours), and its training labels took the readings of polyphonic characters from a 1.9M-parameter classifier instead of
pypinyin's default. The scripts match the code that produced it on a 160-clip subset; a full run has not been done.

## Limitations

- Naturalness has not been measured (no MOS or UTMOS); the voice is thinner than one from a neural vocoder.
- One voice, Mandarin only. Latin letters are spelled out.
- The rule-based front end misreads some polyphonic characters, e.g. 得 in 处理得 as de2.
- The test sets were also used during development.

## License

Apache-2.0 for code and weights ([LICENSE](LICENSE)); third-party sources are in [NOTICE](NOTICE). The voice is
synthetic (Qwen3-TTS preset "Serena"); do not use it to impersonate anyone.
