"""Mandarin token inventory of the acoustic model.

A token is an initial or a final (erhua finals are separate tokens, e.g. 'uar'); the tone is a parallel feature on
the final (1-4, 5 neutral; 0 on initials, punctuation and specials). Words from the front end's segmentation are
separated by <sp>; punctuation marks are tokens that may carry pauses. Finals are written in the full form
(iou, uei, uen, v for ü) and the apical vowels are split: 'ii' after z c s, 'iii' after zh ch sh r.

The inventory is fixed by the trained checkpoint: do not reorder or remove symbols.
"""
import re

SPECIALS = ('<pad>', '<bos>', '<eos>', '<sp>', '<unk>')
PUNCTUATION = ('，', '。', '？', '！', '；', '：', '、', '“', '”', '…', '—', '（', '）')
INITIALS = ('b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x', 'zh', 'ch', 'sh', 'r', 'z', 'c', 's')
BASE_FINALS = ('a', 'o', 'e', 'ê', 'ai', 'ei', 'ao', 'ou', 'an', 'en', 'ang', 'eng', 'ong', 'er',
               'i', 'ii', 'iii', 'ia', 'ie', 'iao', 'iou', 'ian', 'in', 'iang', 'ing', 'iong',
               'u', 'ua', 'uo', 'uai', 'uei', 'uan', 'uen', 'uang', 'ueng',
               'v', 've', 'van', 'vn', 'm', 'n', 'ng')
ERHUA_FINALS = tuple(f + 'r' for f in BASE_FINALS if f not in ('er', 'ê', 'm', 'n', 'ng'))
FINALS = BASE_FINALS + ERHUA_FINALS
PHONES = INITIALS + FINALS
SYMBOLS = SPECIALS + PUNCTUATION + PHONES  # append-only once a checkpoint exists
# 'er' occurs twice in SYMBOLS (the final of 儿 and the erhua form of 'e'); like the training code, the mapping keeps
# the later index for both.
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID['<unk>']}
VOWELS = FINALS
VOICELESS = frozenset(('p', 't', 'k', 'f', 'h', 'j', 'q', 'x', 'zh', 'ch', 'sh', 'z', 'c', 's'))
TONE_LEVELS = 6  # 0 none, 1-4, 5 neutral

PUNCT_MAP = {',': '，', '.': '。', '?': '？', '!': '！', ';': '；', ':': '：', '"': '“', '「': '“', '」': '”',
             '『': '“', '』': '”', '‘': '“', '’': '”', '《': '“', '》': '”', '...': '…', '·': '、', '-': '—', '~': '—',
             '(': '（', ')': '）', '【': '（', '】': '）'}

LETTERS = {  # Latin letters read as in Mandarin speech (only a handful occur in the test texts)
    'A': 'ei1', 'B': 'bi4', 'C': 'xi1', 'D': 'di4', 'E': 'yi4', 'F': 'ai1 fu5', 'G': 'ji4', 'H': 'ai1 qi1',
    'I': 'ai4', 'J': 'jie4', 'K': 'kai4', 'L': 'ai2 lu5', 'M': 'ai2 mu5', 'N': 'en1', 'O': 'ou1', 'P': 'pi4',
    'Q': 'qiu1', 'R': 'a4 er5', 'S': 'ai1 si5', 'T': 'ti4', 'U': 'you1', 'V': 'wei1', 'W': 'da2 bu5 liu5',
    'X': 'ai2 ke4 si5', 'Y': 'wai4', 'Z': 'zei4'}


def split_syllable(syl):
    """'zhuang4' -> ('zh', 'uang', 4); 'yuan2' -> (None, 'van', 2); 'huar1' -> ('h', 'uar', 1)."""
    tone = int(syl[-1]) if syl[-1].isdigit() else 5
    s = syl[:-1] if syl[-1].isdigit() else syl
    s = s.replace('ü', 'v').replace('u:', 'v')
    er = s.endswith('r') and s != 'er' and len(s) > 1
    if er:
        s = s[:-1]
        if s == 'er':  # 儿 merged into a preceding 儿 (儿儿): no extra r
            er = False
    if s in ('m', 'n', 'ng'):
        return None, s + ('r' if er else ''), tone
    if s in ('hm', 'hng'):
        return 'h', s[1:], tone
    ini = next((p for p in ('zh', 'ch', 'sh') if s.startswith(p)), None)
    if ini is None and s[:1] in INITIALS:
        ini = s[:1]
    rest = s[len(ini):] if ini else s
    if ini is None:
        if s.startswith('y'):
            rest = {'yi': 'i', 'yin': 'in', 'ying': 'ing', 'yu': 'v', 'yue': 've', 'yuan': 'van', 'yun': 'vn',
                    'you': 'iou', 'yo': 'iou'}.get(s, 'i' + s[1:])  # yo (哟) has no final of its own here
        elif s.startswith('w'):
            rest = {'wu': 'u', 'wong': 'ueng'}.get(s, 'u' + s[1:])
            rest = {'uei': 'uei', 'uen': 'uen'}.get(rest, rest)
    else:
        if ini in ('j', 'q', 'x') and rest.startswith('u'):
            rest = 'v' + rest[1:]
        rest = {'iu': 'iou', 'ui': 'uei', 'un': 'uen'}.get(rest, rest)
        if rest == 'i' and ini in ('z', 'c', 's'):
            rest = 'ii'
        elif rest == 'i' and ini in ('zh', 'ch', 'sh', 'r'):
            rest = 'iii'
        elif rest == 'ue':
            rest = 've'
    fin = rest + ('r' if er else '')
    if fin not in SYMBOL_TO_ID:
        raise ValueError(f'unknown final {fin!r} in {syl!r}')
    return ini, fin, tone


def tokens(text, surface, spans):
    """text: normalised sentence; surface: per-char syllables (None for non-CJK and merged 儿); spans: word spans
    [(start, end, word, pos)] over CJK words. Returns (symbols, tones, char_of_token)."""
    word_at = {}
    for a, b, _, _ in spans:
        for i in range(a, b):
            word_at[i] = a
    sym, tone, owner = [], [], []
    prev_word = None
    i = 0
    while i < len(text):
        c = text[i]
        syl = surface[i] if i < len(surface) else None
        if syl is not None:
            w = word_at.get(i, i)
            if prev_word is not None and w != prev_word and sym and sym[-1] not in PUNCTUATION:
                sym.append('<sp>'); tone.append(0); owner.append(None)
            prev_word = w
            ini, fin, t = split_syllable(syl)
            if ini:
                sym.append(ini); tone.append(0); owner.append(i)
            sym.append(fin); tone.append(t); owner.append(i)
        elif c.upper() in LETTERS and c.isascii() or c in 'ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ':
            letter = c.upper() if c.isascii() else chr(ord(c.upper()) - 0xFEE0)
            if sym and sym[-1] not in PUNCTUATION and sym[-1] != '<sp>':
                sym.append('<sp>'); tone.append(0); owner.append(None)
            for s in LETTERS[letter].split():
                ini, fin, t = split_syllable(s)
                if ini:
                    sym.append(ini); tone.append(0); owner.append(i)
                sym.append(fin); tone.append(t); owner.append(i)
            prev_word = ('L', i)
        else:
            p = PUNCT_MAP.get(c, c)
            if p in PUNCTUATION:
                if sym and sym[-1] == '<sp>':
                    sym.pop(); tone.pop(); owner.pop()
                sym.append(p); tone.append(0); owner.append(None)
                prev_word = None
            # other characters (merged 儿 has surface None and is skipped here)
        i += 1
    return sym, tone, owner
