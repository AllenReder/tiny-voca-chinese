"""Mandarin front end: text -> (symbols, tones) for the acoustic model. No trainable parameters.

1. text normalisation (numbers, dates, units, traditional -> simplified): PaddleSpeech's zh_normalization;
2. word segmentation and part-of-speech tags: jieba;
3. one reading per character: pypinyin's default dictionary (一 -> yi1, 不 -> bu4 before the sandhi rules);
4. rules, adapted from PaddleSpeech's tone_sandhi.py:
   - 一 / 不 sandhi;
   - third-tone runs: inside a stretch without punctuation, every third tone directly followed by a third tone
     becomes second (across word boundaries too);
   - neutral tone ("lite"): PaddleSpeech's word-level rules without the directional-complement and locative rules.
     They leave characters with several readings (data/polyphonic_chars.txt) alone, except 个;
   - erhua: a word-final 儿 merges into the preceding syllable unless the word is on PaddleSpeech's exception list;
5. tokens (symbols.py): initials and finals with the tone as a parallel feature, <sp> between words.
"""
import os
import re
import unicodedata
from functools import lru_cache

import jieba
import jieba.posseg as psg

from . import symbols as S
from ._vendor.paddlespeech.tone_sandhi import ToneSandhi

jieba.setLogLevel(60)
CJK = re.compile(r'[一-鿿]')

MUST_ERHUA = {"小院儿", "胡同儿", "范儿", "老汉儿", "撒欢儿", "寻老礼儿", "妥妥儿", "媳妇儿"}
NOT_ERHUA = {
    "虐儿", "为儿", "护儿", "瞒儿", "救儿", "替儿", "有儿", "一儿", "我儿", "俺儿", "妻儿", "拐儿", "聋儿", "乞儿", "患儿",
    "幼儿", "孤儿", "婴儿", "婴幼儿", "连体儿", "脑瘫儿", "流浪儿", "体弱儿", "混血儿", "蜜雪儿", "舫儿", "祖儿", "美儿",
    "应采儿", "可儿", "侄儿", "孙儿", "侄孙儿", "女儿", "男儿", "红孩儿", "花儿", "虫儿", "马儿", "鸟儿", "猪儿", "猫儿",
    "狗儿", "少儿"}  # PaddleSpeech zh_frontend.py

_TONE_MARKS = {'̄': 1, '́': 2, '̌': 3, '̀': 4}


def norm_pinyin(s):
    """Canonical pinyin: lowercase, ü written v, tone digit 1-5 (5 = neutral). 'lǜ' -> 'lv4', 'de' -> 'de5'."""
    s = unicodedata.normalize('NFD', s.strip().lower())
    s = s.replace('u:', 'v').replace('ɑ', 'a').replace('•', '').replace('·', '')
    tone = None
    if s and s[-1].isdigit():
        tone, s = int(s[-1]), s[:-1]
    out = []
    for ch in s:
        if ch in _TONE_MARKS:
            tone = _TONE_MARKS[ch] if tone is None else tone
        elif ch == '̈':  # combining diaeresis: u + ¨ -> v
            if out and out[-1] == 'u':
                out[-1] = 'v'
        else:
            out.append(ch)
    return unicodedata.normalize('NFC', ''.join(out)) + str(tone if tone else 5)


@lru_cache(maxsize=1)
def polyphonic_chars():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'polyphonic_chars.txt')
    with open(path, encoding='utf-8') as f:
        return frozenset(line.strip() for line in f if line.strip() and not line.startswith('#'))


def polyphonic_mask(text):
    chars = polyphonic_chars()
    return [bool(CJK.match(c)) and c not in '一不' and c in chars for c in text]


def base_readings(text):
    """pypinyin (default dictionary) readings for every CJK character; None elsewhere. 一 -> yi1, 不 -> bu4."""
    from pypinyin import lazy_pinyin, Style
    # placeholder '\x00' instead of None: pypinyin passes callback results through its style conversion
    r = lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda s: ['\x00'] * len(s))
    if len(r) != len(text):
        r = [lazy_pinyin(c, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda s: ['\x00'])[0] for c in text]
    out = []
    for c, p in zip(text, r):
        if not CJK.match(c) or p == '\x00':
            out.append(None)
        elif c == '一':
            out.append('yi1')
        elif c == '不':
            out.append('bu4')
        else:
            out.append(norm_pinyin(p))
    return out


class Rules(ToneSandhi):
    def _merge_three(self, seg, readings, which):
        offs, o = [], 0
        for w, _ in seg:
            offs.append(o)
            o += len(w)
        fin = [[(readings[offs[i] + k] or 'x0') for k in range(len(w))] for i, (w, _) in enumerate(seg)]
        new, merged = [], [False] * len(seg)
        for i, (w, p) in enumerate(seg):
            if i > 0 and not merged[i - 1]:
                a, b = fin[i - 1], fin[i]
                cond = (self._all_tone_three(a) and self._all_tone_three(b)) if which == 1 else \
                       (a[-1][-1] == '3' and b[0][-1] == '3')
                if cond and not self._is_reduplication(seg[i - 1][0]) and len(seg[i - 1][0]) + len(w) <= 3:
                    new[-1][0] += w
                    merged[i] = True
                    continue
            new.append([w, p])
        return new

    def pre_merge(self, seg, readings):
        seg = [list(x) for x in self._merge_bu([tuple(x) for x in seg])]
        seg = [list(x) for x in self._merge_yi([tuple(x) for x in seg])]
        seg = self._merge_reduplication(seg)
        seg = self._merge_three(seg, readings, 1)
        seg = self._merge_three(seg, readings, 2)
        seg = self._merge_er(seg)
        return seg

    def apply(self, text, readings, polyphonic):
        """Returns (surface, spans): per-character syllables (None for non-CJK characters and for the 儿 of a merged
        erhua syllable) and the word segmentation [(start, end, word, pos)] over CJK words."""
        seg = self.pre_merge([list(x) for x in psg.lcut(text)], readings)
        surface, pre = list(readings), list(readings)
        spans, off = [], 0
        for word, pos in seg:
            n = len(word)
            fin = surface[off:off + n]
            if n and all(f is not None for f in fin):
                pre[off:off + n] = self._neutral_lite(word, pos, list(fin), polyphonic[off:off + n])
                fin = self._bu_sandhi(word, list(pre[off:off + n]))
                fin = self._yi_sandhi(word, fin)
                surface[off:off + n] = fin
                spans.append((off, off + n, word, pos))
            off += n
        self._three_runs(text, pre, surface)
        for a, b, word, pos in spans:
            surface[a:b] = self._erhua(word, pos, surface[a:b])
        return surface, spans

    def _neutral_lite(self, word, pos, fin, polyphonic):
        if word in self.must_not_neural_tone_words:
            return fin
        new = list(fin)
        for j in range(1, len(word)):
            if word[j] == word[j - 1] and pos[0] in {'n', 'v', 'a'}:
                new[j] = new[j][:-1] + '5'
        ge = word.find('个')
        if word[-1] in '吧呢啊呐噻嘛吖嗨呐哦哒滴哩哟喽啰耶喔诶':
            new[-1] = new[-1][:-1] + '5'
        elif word[-1] in '的地得' and len(word) == 1:
            new[-1] = new[-1][:-1] + '5'
        elif len(word) == 1 and word in '了着过' and pos in {'ul', 'uz', 'ug'}:
            new[-1] = new[-1][:-1] + '5'
        elif len(word) > 1 and word[-1] in '们子' and pos in {'r', 'n'}:
            new[-1] = new[-1][:-1] + '5'
        elif (ge >= 1 and (word[ge - 1].isnumeric() or word[ge - 1] in '几有两半多各整每做是一这那')) or word == '个':
            new[ge] = new[ge][:-1] + '5'
        elif word in self.must_neural_tone_words or word[-2:] in self.must_neural_tone_words:
            new[-1] = new[-1][:-1] + '5'
        return [nw if (not polyphonic[i] or word[i] == '个') else f for i, (f, nw) in enumerate(zip(fin, new))]

    @staticmethod
    def _three_runs(text, pre, surface):
        i = 0
        while i < len(text):
            if surface[i] is None or not pre[i].endswith('3') or text[i] in '一不':
                i += 1
                continue
            j = i
            while j + 1 < len(text) and surface[j + 1] is not None and pre[j + 1].endswith('3') \
                    and text[j + 1] not in '一不':
                j += 1
            for k in range(i, j):
                surface[k] = surface[k][:-1] + '2'
            i = j + 1

    def _erhua(self, word, pos, fin):
        if word[-1] != '儿' or len(word) < 2:
            return fin
        if fin[-1] == 'er1':
            fin[-1] = 'er2'
        if word not in MUST_ERHUA and (word in NOT_ERHUA or pos in {'a', 'j', 'nr'}):
            return fin
        if fin[-1] in ('er2', 'er5') and word[-2:] not in NOT_ERHUA and fin[-2] is not None:
            fin[-2] = fin[-2][:-1] + 'r' + fin[-2][-1]
            fin[-1] = None
        return fin


class Frontend:
    def __init__(self, normalize=True):
        from ._vendor.paddlespeech.zh_normalization import TextNormalizer
        self._tn = TextNormalizer() if normalize else None
        self.rules = Rules()

    def normalize(self, text):
        return ''.join(self._tn.normalize(text)) if self._tn else text

    def __call__(self, text):
        """-> dict(text: normalised text, pinyin: per-character syllables (None where nothing is read),
        symbols: tokens, tones: tone per token, owners: index in text of the character each token belongs to)."""
        t = self.normalize(text)
        surface, spans = self.rules.apply(t, base_readings(t), polyphonic_mask(t))
        sym, tone, owner = S.tokens(t, surface, spans)
        return dict(text=t, pinyin=surface, symbols=sym, tones=tone, owners=owner)
