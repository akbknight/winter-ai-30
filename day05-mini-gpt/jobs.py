"""O*NET job descriptions, split by occupation, and a small byte-pair tokenizer."""
import csv
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

END = "<end>"
PIECES = re.compile(r" ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s")
BASE = ["\n"] + [chr(i) for i in range(32, 127)]


def read(folder):
    """[(code, title, description, tasks)], one for every occupation that has tasks."""
    tasks = defaultdict(list)
    with open(Path(folder) / "task_statements.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tasks[r["O*NET-SOC Code"]].append(" ".join(r["Task"].split()))
    with open(Path(folder) / "occupation_data.csv", encoding="utf-8-sig", newline="") as f:
        rows = [(r["O*NET-SOC Code"], r["Title"].strip(), " ".join(r["Description"].split())) for r in csv.DictReader(f)]
    return [(*r, tasks[r[0]]) for r in rows if r[0] in tasks]


def part_of(code):
    """Occupations with the same 6-digit code are close cousins, so they stay in the same part."""
    n = zlib.crc32(code[:7].encode()) % 10
    return "test" if n == 0 else "check" if n == 1 else "train"


def split(jobs):
    """80% to learn from, 10% to pick settings, 10% for the final test. A test task never repeats one from training word for word."""
    parts, seen = {"train": [], "check": [], "test": []}, set()
    for j in jobs:
        parts[part_of(j[0])].append(j)
    for name in parts:
        parts[name] = [(c, title, about, [t for t in tasks if t.lower() not in seen]) for c, title, about, tasks in parts[name]]
        parts[name] = [j for j in parts[name] if j[3]]
        seen |= {t.lower() for j in parts[name] for t in j[3]}
    return parts


def head(title, about):
    return f"# {title}\n{about}\n"


def line(task):
    return f"- {task}\n"


class Tokenizer:
    """Start from single characters and keep joining the pair that shows up most."""

    def __init__(self, merges):
        self.merges = {tuple(m): i for i, m in enumerate(merges)}
        self.names = [END, *BASE, *("".join(m) for m in merges)]
        self.ids = {}
        for i, name in enumerate(self.names):
            self.ids.setdefault(name, i)
        self.known = {}

    @classmethod
    def learn(cls, text, size):
        words = [[list(w), n] for w, n in Counter(PIECES.findall(text)).items()]
        count, where = Counter(), defaultdict(set)
        for i, (w, n) in enumerate(words):
            for pair in zip(w, w[1:]):
                count[pair] += n
                where[pair].add(i)
        merges = []
        while len(merges) < size - len(BASE) - 1 and count:
            best = max(count, key=lambda p: (count[p], p))
            if count[best] < 2:
                break
            merges.append(best)
            for i in list(where[best]):
                w, n = words[i]
                for pair in zip(w, w[1:]):
                    count[pair] -= n
                    where[pair].discard(i)
                words[i][0] = w = join(w, best)
                for pair in zip(w, w[1:]):
                    count[pair] += n
                    where[pair].add(i)
            count += Counter()  # drops the pairs that are gone
        return cls(merges)

    def encode(self, text):
        out = []
        for word in PIECES.findall(text):
            if word not in self.known:
                w = list(word)
                while len(w) > 1:
                    best = min(zip(w, w[1:]), key=lambda p: self.merges.get(p, 1e9))
                    if best not in self.merges:
                        break
                    w = join(w, best)
                self.known[word] = [self.ids[x] for x in w]
            out += self.known[word]
        return out

    def decode(self, ids):
        return "".join(self.names[i] for i in ids)


def join(word, pair):
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            out.append(word[i] + word[i + 1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out
