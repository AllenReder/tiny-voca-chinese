"""Draws docs/architecture.svg and docs/architecture.zh.svg (needs matplotlib).

    python docs/architecture.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

LEARNED = dict(fc='#DCE8F7', ec='#2E6BB0')      # modules with parameters
FIXED = dict(fc='#EDEDED', ec='#6B6B6B')        # rules and signal processing, no parameters
CONDITION = dict(fc='#FCE8C8', ec='#B86E00')    # conditional inputs
DATA = dict(fc='#FFFFFF', ec='#333333')
INK, MUTED = '#1F1F1F', '#5C5C5C'

TEXT = {
    'en': dict(
        text='Text', wave='24 kHz waveform',
        frontend=('Front end (rules)', 'text normalisation · pypinyin readings\ntone sandhi · neutral tone · erhua'),
        embed=('Token embedding', '118 symbols: initials, finals, punctuation, word boundary'),
        encoder=('Text encoder', '4 transformer blocks, 192 channels'),
        duration=('Duration predictor', 'frames per token · pause or no pause'),
        expand=('Expand to frames', 'each token repeated for its duration, 94 frames per second'),
        prosody=('Prosody predictor', '2 transformer blocks → pitch, voicing, energy per frame'),
        decoder=('Acoustic decoder', '5 transformer blocks → harmonic and noise envelopes'),
        synth=('Source-filter synthesis', 'pulse train at the predicted pitch × harmonic envelope\n+ noise × noise envelope'),
        tone='tone of each token', voice='voice', speed='speed', position='position in the token',
        feedback='predicted pitch,\nvoicing, energy', seed='seed (noise)', pitch='pitch',
        model='Acoustic model: 4,545,547 parameters',
        legend=('learned', 'no parameters', 'conditional input'), count='parameters',
        params=dict(frontend='0', embed='24 k', encoder='1.59 M', duration='0.12 M', expand='1 k', prosody='0.80 M',
                    decoder='2.01 M', synth='0'),
        fonts=['DejaVu Sans']),
    'zh': dict(
        text='文本', wave='24 kHz 波形',
        frontend=('前端（纯规则）', '文本规范化 · pypinyin 读音\n变调 · 轻声 · 儿化'),
        embed=('音素嵌入', '118 个符号：声母、韵母、标点、词边界'),
        encoder=('文本编码器', '4 层 Transformer，192 维'),
        duration=('时长预测', '每个音素的帧数 · 是否停顿'),
        expand=('按时长展开到帧', '每个音素重复其帧数，每秒 94 帧'),
        prosody=('韵律预测', '2 层 Transformer → 逐帧音高、清浊、能量'),
        decoder=('声学解码器', '5 层 Transformer → 谐波与噪声的谱包络'),
        synth=('源-滤波器合成', '按预测音高生成的脉冲串 × 谐波包络\n+ 噪声 × 噪声包络'),
        tone='每个音素的声调', voice='音色', speed='语速', position='帧在音素内的位置',
        feedback='预测的音高、\n清浊、能量', seed='随机种子（噪声）', pitch='音高',
        model='声学模型：4,545,547 个参数',
        legend=('有参数', '无参数', '条件输入'), count='参数量',
        params=dict(frontend='0', embed='2.4 万', encoder='159 万', duration='12 万', expand='0.1 万', prosody='80 万',
                    decoder='201 万', synth='0'),
        fonts=['PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', 'Source Han Sans SC', 'Microsoft YaHei',
               'WenQuanYi Micro Hei', 'SimHei', 'Arial Unicode MS']),
}

X0, X1 = 33, 75          # main column
XC = (X0 + X1) / 2
XL = 15.5                # centre of the conditional inputs
ROWS = dict(text=110, frontend=99.5, embed=84, encoder=73, duration=62, expand=51, prosody=40, decoder=29, synth=16.5, wave=5.5)
H = 7.4


def box(ax, x, y, w, h, style, radius=1.2, lw=1.2):
    ax.add_patch(FancyBboxPatch((x - w / 2 + radius, y - h / 2 + radius), w - 2 * radius, h - 2 * radius,
                                boxstyle=f'round,pad={radius}', lw=lw, **style))


def arrow(ax, points, color=INK, lw=1.2):
    """Polyline through the points, with an arrow head at the end."""
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, solid_capstyle='round')
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>', mutation_scale=11, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def draw(lang, path):
    t = TEXT[lang]
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in t['fonts'] if f in available), None)
    if family is None:
        raise SystemExit(f'none of these fonts is installed: {t["fonts"]}')
    plt.rcParams.update({'font.family': family, 'svg.fonttype': 'path'})
    fig, ax = plt.subplots(figsize=(9.0, 10.3))
    ax.set_xlim(0, 100); ax.set_ylim(0, 114.5); ax.axis('off')
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(0, 0, 1, 1)

    # acoustic model outline
    top, bottom = ROWS['embed'] + H / 2 + 4.6, ROWS['decoder'] - H / 2 - 2.2
    ax.add_patch(FancyBboxPatch((2.5, bottom), 95, top - bottom, boxstyle='round,pad=0,rounding_size=1.5', fc='none',
                                ec='#9A9A9A', lw=1.0, ls=(0, (5, 4))))
    ax.text(96, top - 2.2, t['model'], ha='right', va='center', fontsize=10, color=MUTED)

    for name in ('text', 'wave'):
        box(ax, XC, ROWS[name], 24, 5, DATA, radius=2.4)
        ax.text(XC, ROWS[name], t[name], ha='center', va='center', fontsize=11.5, color=INK)
    for name, style in (('frontend', FIXED), ('embed', LEARNED), ('encoder', LEARNED), ('duration', LEARNED),
                        ('expand', LEARNED), ('prosody', LEARNED), ('decoder', LEARNED), ('synth', FIXED)):
        y, h = ROWS[name], H + (1.6 if '\n' in t[name][1] else 0)
        box(ax, XC, y, X1 - X0, h, style)
        lines = t[name][1].count('\n') + 1
        ax.text(XC, y + (1.55 if lines == 1 else 2.35), t[name][0], ha='center', va='center', fontsize=11.5, color=INK,
                fontweight='bold')
        ax.text(XC, y - (1.6 if lines == 1 else 1.25), t[name][1], ha='center', va='center', fontsize=8.6, color=MUTED,
                linespacing=1.35)
        ax.text(X1 + 5.2, y, t['params'][name], ha='left', va='center', fontsize=9.5, color=MUTED)

    # main flow
    order = ['text', 'frontend', 'embed', 'encoder', 'duration', 'expand', 'prosody', 'decoder', 'synth', 'wave']
    height = {n: (5 if n in ('text', 'wave') else H + (1.6 if '\n' in t[n][1] else 0)) for n in order}
    for a, b in zip(order, order[1:]):
        arrow(ax, [(XC, ROWS[a] - height[a] / 2), (XC, ROWS[b] + height[b] / 2)])

    def pill(y, label, h=4.4, w=23):
        box(ax, XL, y, w, h, CONDITION, radius=1.6, lw=1.1)
        ax.text(XL, y, label, ha='center', va='center', fontsize=8.8, color=INK, linespacing=1.25)
        arrow(ax, [(XL + w / 2, y), (X0, y)], color=CONDITION['ec'])

    pill(ROWS['embed'] + 2.0, t['tone'], h=3.4)
    pill(ROWS['embed'] - 2.0, t['voice'], h=3.4)
    pill(ROWS['duration'], t['speed'], h=3.4)
    pill(ROWS['expand'] + 2.0, t['position'], h=3.4)
    pill(ROWS['expand'] - 2.0, t['voice'], h=3.4)
    pill(ROWS['decoder'], t['feedback'], h=5.4)
    pill(ROWS['synth'], t['seed'], h=3.4)
    # the tone comes from the front end; the prosody predictions condition the decoder
    arrow(ax, [(X0, ROWS['frontend']), (XL, ROWS['frontend']), (XL, ROWS['embed'] + 2.0 + 1.7)], color=CONDITION['ec'])
    arrow(ax, [(X0, ROWS['prosody']), (XL, ROWS['prosody']), (XL, ROWS['decoder'] + 2.7)], color=CONDITION['ec'])
    # the predicted pitch drives the oscillator
    xr = X1 + 3.2
    arrow(ax, [(X1, ROWS['prosody'] - 1.5), (xr, ROWS['prosody'] - 1.5), (xr, ROWS['synth']), (X1, ROWS['synth'])],
          color=CONDITION['ec'])
    ax.text(xr + 1.2, (ROWS['prosody'] + ROWS['decoder']) / 2, t['pitch'], ha='left', va='center', fontsize=8.8, color=INK)

    ax.text(X1 + 5.2, ROWS['text'], t['count'], ha='left', va='center', fontsize=8.8, color=MUTED)
    # legend
    for k, (style, label) in enumerate(zip((LEARNED, FIXED, CONDITION), t['legend'])):
        y = ROWS['text'] + 1.4 - 3.4 * k
        box(ax, 5, y, 3.2, 2.4, style, radius=0.6, lw=1.0)
        ax.text(7.6, y, label, ha='left', va='center', fontsize=8.8, color=MUTED)
    fig.savefig(path, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    draw('en', os.path.join(here, 'architecture.svg'))
    draw('zh', os.path.join(here, 'architecture.zh.svg'))
