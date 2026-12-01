# tiny-voca-chinese

[English](README.md) | 中文

一个 450 万参数的普通话语音合成模型，只有一个固定女声，由 Qwen3-TTS 1.7B 蒸馏而来。
单个 CPU 线程上的合成速度是实时的 60–200 倍，不需要 GPU，也没有神经声码器。模型文件 18 MB。

试听：[天气](samples/weather.mp3) · [数字](samples/speed.mp3) · [日期](samples/date.mp3) ·
[多音字](samples/polyphone.mp3)

## 用法

```bash
pip install git+https://github.com/AllenReder/tiny-voca-chinese     # Python ≥ 3.10，PyTorch ≥ 2.4
tiny-voca-chinese "今天天气不错，我们去公园走走吧。" -o out.wav
```

```python
from tiny_voca_chinese import TTS

tts = TTS()
wave = tts("这个模型只有四百五十万个参数。", speed=1.0)   # float32 numpy 数组，24 kHz
```

模型在第一次使用时从 [Hugging Face](https://huggingface.co/AllenReder/tiny-voca-chinese)（或 GitHub release）下载到
`~/.cache/tiny-voca-chinese/`；也可以用 `--model` / `TTS(model_path)` 指定本地文件。
长文本会在标点处切段合成。批量输入和语速等选项见 `tiny-voca-chinese -h`。

在 Apple 芯片上，`pip install mlx` 后加 `--device mlx` / `TTS(device="mlx")`，同一个模型会用
[MLX](https://github.com/ml-explore/mlx) 在 GPU 上运行，快约 3 倍。

## 模型

<p align="center"><img src="docs/architecture.zh.svg" width="720" alt="模型结构"></p>

纯规则前端（文本规范化、pypinyin 读音、变调、轻声、儿化）把文本变成声母和韵母，每个带一个声调。
声学模型（[tiny-voca](https://github.com/n4ze3m/tiny-voca)）先预测时长，再预测音高、清浊和能量，最后预测源-滤波器合成器的谱包络：
脉冲串和噪声逐帧滤波，得到波形。

## 结果

| 系统 | 参数量 | test-zh CER ↓ | test-hard CER ↓ | 读音错误率 ↓ | RTF ↓ |
|---|---|---|---|---|---|
| 真人录音 | – | 1.25 | – | 4.21 | – |
| **tiny-voca-chinese** | **4.5M** | **2.00** | 7.63 | 9.60 | **0.017** |
| Qwen3-TTS 1.7B（教师） | 1.7B | 1.64 | 12.67 | 10.88 | – |
| Matcha-TTS 标贝版 + Vocos | 约 50M | 2.59 | 7.59 | 8.66 † | 0.094 |
| Kokoro v1.1-zh | 82M | 2.73 | 8.72 | 9.82 | 0.87 |
| tiny-voca-zh（blue-buff） | 4.5M | 3.33 | 15.00 | 13.25 | 0.017 |
| MeloTTS zh_en | – | 8.54 | 17.54 | 25.73 | 0.73 |

- **CER**（%）：按 [Seed-TTS-eval](https://github.com/BytedanceSpeech/seed-tts-eval) 的口径，测试集是 test-zh（2,020 句）和
  test-hard（400 句）。我们 test-zh 数字的 95% 区间是 1.83–2.18。
- **读音错误率**（%）：1,000 句标贝（BZNSYP）句子上的带调音节错误率，用 `training/tone_asr.py` 的识别器测量；4.21 是它在
  真人录音上的误差。同一个识别器筛过我们的训练数据，这一列对我们的模型有利。† Matcha 的训练数据里有这些句子。
- **RTF**：合成用时 / 音频时长，AMD EPYC 9654 单线程，计入前端。

| 设备 | 线程数 | 实时倍数 | 每句用时中位数 | 内存峰值 |
|---|---|---|---|---|
| AMD EPYC 9654 | 1 | 58 | 68 ms | 740 MB |
| AMD EPYC 9654 | 4 | 70 | 58 ms | 750 MB |
| Apple M5 Pro | 1 | 200 | 20 ms | 430 MB |
| Apple M5 Pro | 4 | 97 | 42 ms | 430 MB |
| Apple M5 Pro GPU（MLX） | – | 660 | 6 ms | 320 MB |

在 test-zh 的 100 句上测得，平均每句 4 秒。Apple 芯片上单线程最快，建议加 `--threads 1`。

## 训练

在克隆下来的仓库根目录运行，需要一张 GPU。注释里的数字是发布模型的。

```bash
pip install -e . -r training/requirements.txt

# 1. 教师要读的文本：AISHELL-3 转写、维基百科句子、数字模板句（38,750 条）
python -m training.texts --out data/texts.jsonl --aishell3 AISHELL-3/*/content.txt \
    --sentences wiki_sentences.txt --exclude seedtts_testset/zh/meta.lst seedtts_testset/zh/hardcase.lst
# 2. 教师合成：Qwen3-TTS 1.7B CustomVoice，音色 Serena（H200 上每小时合成约 11 小时语音）
python -m training.teacher --texts data/texts.jsonl --out data/audio
# 3. 音素、由 Paraformer-zh 时间戳得到的时长、声学特征（32,857 条通过检查）
python -m training.annotate --manifests data/audio/manifest.*.jsonl --out data/ann
# 4. 带调识别器筛掉教师读音与标注不一致的音频（剩 22,877 条，20.5 小时）
python -m training.tone_asr train --aishell3 AISHELL-3 --out runs/tone_asr
python -m training.tone_asr filter --model runs/tone_asr --data data/ann
# 5. 声学模型：104,000 步，H200 上 4.0 小时
python -m training.train --data data/ann --output runs/zh5m

python -m training.evaluate cer --meta seedtts_testset/zh/meta.lst --out eval/test-zh --model runs/zh5m/model.pt
python -m training.evaluate speed --meta seedtts_testset/zh/meta.lst
```

发布的模型与上述流程有两处不同：它是和另一个教师音色一起训练的（多出 19.1 小时语音）；训练标注里多音字的读音来自一个
190 万参数的分类器，而不是 pypinyin 的默认读音。这些脚本在 160 条音频的子集上与产生该模型的代码一致，但还没有完整训练过一次。

## 局限

- 自然度没有测过（没有 MOS 或 UTMOS）；音色比神经声码器的单薄。
- 只有一个音色，只支持普通话。拉丁字母按字母逐个读。
- 纯规则前端会读错一些多音字，例如「处理得」的「得」读成 de2。
- 测试集在开发过程中也用过。

## 许可

代码和权重均为 Apache-2.0（[LICENSE](LICENSE)），第三方来源见 [NOTICE](NOTICE)。
音色是合成的（Qwen3-TTS 预设音色 Serena），请勿用于冒充他人。
