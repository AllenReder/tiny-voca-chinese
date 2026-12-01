"""Step 1: the list of texts the teacher will read.

    python -m training.texts --out data/texts.jsonl \
        --aishell3 AISHELL-3/train/content.txt AISHELL-3/test/content.txt \
        --sentences wiki_sentences.txt \
        --exclude seedtts_testset/zh/meta.lst seedtts_testset/zh/hardcase.lst

Sources: AISHELL-3 transcripts, any file with one sentence per line, and template sentences for numbers, dates,
money, units and phone numbers. Every text is normalised here and the teacher reads the normalised text, so the
teacher and the front end agree on how numbers are said. A text that contains, or is contained in, a text of an
--exclude file (at least 8 characters, punctuation ignored) is left out; use this for evaluation texts.
Each output line: {"id", "source", "raw", "text"}.
"""
import argparse
import json
import random
import re

from tiny_voca_chinese.frontend import CJK, Frontend


def key(text):
    return ''.join(c for c in text if CJK.match(c) or c.isalnum())


def templates(rng, n):
    units = ['公里', '千克', '米', '厘米', '毫升', '平方米', '度', '个小时', '分钟', '天', '元', '人', '台', '吨']
    out = []
    for _ in range(n):
        k = rng.randrange(7)
        if k == 0:
            out.append(f'{rng.randrange(1950, 2031)}年{rng.randrange(1, 13)}月{rng.randrange(1, 29)}日，天气晴转多云。')
        elif k == 1:
            out.append(f'这次一共花了{rng.randrange(2, 99999)}.{rng.randrange(10, 99)}元，比上次多了{rng.randrange(2, 60)}%。')
        elif k == 2:
            out.append(f'请拨打{rng.choice(["138", "139", "186", "155"])}{rng.randrange(10000000, 99999999)}联系我们。')
        elif k == 3:
            out.append(f'全程大约{rng.randrange(2, 900)}{rng.choice(units)}，预计{rng.randrange(1, 13)}点{rng.randrange(0, 60)}分到达。')
        elif k == 4:
            out.append(f'第{rng.randrange(1, 200)}届比赛共有{rng.randrange(2, 5000)}名选手参加，最终比分是{rng.randrange(0, 9)}比{rng.randrange(0, 9)}。')
        elif k == 5:
            out.append(f'今年的增长率约为{rng.randrange(0, 30)}.{rng.randrange(0, 9)}%，总量达到{rng.randrange(2, 999)}万{rng.choice(units)}。')
        else:
            out.append(f'气温从零下{rng.randrange(1, 30)}度升到了{rng.randrange(1, 40)}度，湿度是{rng.randrange(10, 99)}%。')
    return out


def excluded_texts(paths):
    """One text per line; "a|b|c|text" (Seed-TTS-eval lists) and "id<TAB>text" lines are also read."""
    out = []
    for path in paths:
        for line in open(path, encoding='utf-8'):
            line = line.rstrip('\n')
            fields = line.split('|')
            out.append(fields[3] if len(fields) >= 4 else line.split('\t')[-1])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--aishell3', nargs='*', default=[], help='AISHELL-3 content.txt files')
    ap.add_argument('--sentences', nargs='*', default=[], help='files with one sentence per line')
    ap.add_argument('--exclude', nargs='*', default=[], help='texts to keep out of the corpus (evaluation sets)')
    ap.add_argument('--n-aishell3', type=int, default=26000)
    ap.add_argument('--n-sentences', type=int, default=10500)
    ap.add_argument('--n-templates', type=int, default=2250)
    ap.add_argument('--seed', type=int, default=20261201)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    normalize = Frontend().normalize
    ev = [key(t) for t in excluded_texts(a.exclude)]
    ev_set, ev_long, ev_big = set(ev), {k for k in ev if len(k) >= 8}, '\x00'.join(ev)

    def clean(t):
        k = key(t)
        if not k or k in ev_set or (len(k) >= 8 and k in ev_big):
            return False
        return not any(k[i:j] in ev_long for i in range(len(k)) for j in range(i + 8, min(len(k), i + 120) + 1))

    pools = {'aishell3': set(), 'sentences': set()}
    for path in a.aishell3:  # "utt<TAB>字 zi4 字 zi4 ...": characters only, so a full stop is added
        for line in open(path, encoding='utf-8'):
            t = ''.join(line.rstrip('\n').split('\t')[1].split()[0::2])
            if 6 <= len(t) <= 40:
                pools['aishell3'].add(t + '。')
    for path in a.sentences:
        for line in open(path, encoding='utf-8'):
            t = line.strip().replace('▁', '')  # ▁ marks the target character in the CPP polyphone corpus
            if 10 <= len(t) <= 60 and not re.search(r'[A-Za-z]{3,}', t):
                pools['sentences'].add(t)
    pools = {name: sorted(pool) for name, pool in pools.items()}
    pools['template'] = sorted(set(templates(rng, a.n_templates * 2)))
    want = {'aishell3': a.n_aishell3, 'sentences': a.n_sentences, 'template': a.n_templates}
    rows, stats = [], {}
    for name, pool in pools.items():
        rng.shuffle(pool)
        kept, dropped = [], 0
        for t in pool:
            if len(kept) >= want[name]:
                break
            norm = normalize(t)
            if not clean(t) or not clean(norm) or not CJK.search(norm):
                dropped += 1
                continue
            kept.append((name, t, norm))
        stats[name] = dict(pool=len(pool), kept=len(kept), dropped=dropped)
        rows += kept
    rng.shuffle(rows)
    with open(a.out, 'w', encoding='utf-8') as f:
        for i, (source, raw, text) in enumerate(rows):
            f.write(json.dumps(dict(id=f't{i:06d}', source=source, raw=raw, text=text), ensure_ascii=False) + '\n')
    print(json.dumps(dict(stats, total=len(rows), characters=sum(len(r[2]) for r in rows)), ensure_ascii=False))


if __name__ == '__main__':
    main()
