"""Which job does this line come from? One right job, nine wrong ones, all of them new to the GPT.

  python match.py ../data/onet            shared words, counting and the GPT
  python match.py ../data/onet --ready    also a ready-made model (needs Ollama with qwen3-embedding:0.6b)
"""
import json
import math
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import torch

from counts import Counts
from gpt import GPT
from jobs import Tokenizer, head, line, read, split
from train import DEVICE, ROOM, encode, full

HERE = Path(__file__).parent
ASK = "Instruct: Given one task from a job, find the job it belongs to\nQuery: "  # the ready-made model's own way of asking


def load(path):
    """A trained GPT and its tokenizer."""
    saved = torch.load(path, map_location=DEVICE, weights_only=True)
    tok, s = Tokenizer(saved["merges"]), saved["settings"]
    net = GPT(len(tok.names), ROOM, s["width"], s.get("heads", 4), s["layers"], 0).to(DEVICE)
    net.load_state_dict(saved["net"])
    return net, tok


def questions(jobs, seed=0):
    """[(task, ten job numbers with the right one first)]"""
    dice = random.Random(seed)
    return [(t, [i, *dice.sample([k for k in range(len(jobs)) if k != i], 9)]) for i, j in enumerate(jobs) for t in j[3]]


def stems(text, cut):
    return [w[:cut] for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2]


class SharedWords:
    """Words in common, with rare ones counting for more. Endings are cut off so "analyzing" meets "analyze"."""

    def __init__(self, texts, cut):
        self.cut, seen = cut, Counter(w for t in texts for w in set(stems(t, cut)))
        self.weight = {w: math.log((1 + len(texts)) / (1 + n)) + 1 for w, n in seen.items()}
        self.rare = math.log(1 + len(texts)) + 1

    def vector(self, text):
        v = {w: (1 + math.log(n)) * self.weight.get(w, self.rare) for w, n in Counter(stems(text, self.cut)).items()}
        size = math.sqrt(sum(x * x for x in v.values())) or 1
        return {w: x / size for w, x in v.items()}

    def grade(self, jobs, asked):
        about = [self.vector(j[1] + " " + j[1] + " " + j[2]) for j in jobs]
        return [[sum(x * about[k].get(w, 0) for w, x in self.vector(t).items()) for k in ks] for t, ks in asked]


def chance_grade(score, tok, jobs, asked):
    """How likely a model thinks the line is after each job's title and description. `score` takes [(prompt, target)]."""
    about = [tok.encode(head(j[1], j[2])) for j in jobs]
    got = iter(score([(about[k], tok.encode(line(t))) for t, ks in asked for k in ks]))
    return [[sum(next(got)[0]) for _ in ks] for _, ks in asked]


def ready_grade(jobs, asked, ask="", model="qwen3-embedding:0.6b"):
    """How close a ready-made model puts the line to each job's title and description."""
    def embed(texts):
        out = []
        for i in range(0, len(texts), 64):
            body = json.dumps({"model": model, "input": texts[i:i + 64], "options": {"num_ctx": 2048}}).encode()
            with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/embed", body, {"Content-Type": "application/json"}), timeout=300) as r:
                out += json.load(r)["embeddings"]
        v = torch.tensor(out)
        return v / v.norm(dim=1, keepdim=True)
    about, tasks = embed([f"{j[1]}. {j[2]}" for j in jobs]), embed([ask + t for t, _ in asked])
    return [[float(tasks[n] @ about[k]) for k in ks] for n, (_, ks) in enumerate(asked)]


def right(grades):
    """Share where the right job, which is always first in the list, has the best grade. A tie counts as wrong."""
    return round(100 * sum(float(g[0]) > max(map(float, g[1:])) for g in grades) / len(grades), 2)


def together(words, other, mix):
    return [[y + mix * x for x, y in zip(p, q)] for p, q in zip(words, other)]


def best_mix(words, other, mixes):
    """How much the shared words should count next to the other method. Picked on the check jobs."""
    return max(mixes, key=lambda m: right(together(words, other, m)))


if __name__ == "__main__":
    parts = split(read(sys.argv[1]))
    texts = [" ".join([j[1], j[2], *j[3]]) for j in parts["train"]]
    asked = {k: questions(parts[k]) for k in ("check", "test")}
    tries = {cut: right(SharedWords(texts, cut).grade(parts["check"], asked["check"])) for cut in (4, 5, 6, 7, 30)}
    cut = max(tries, key=tries.get)
    early, words = (SharedWords(texts, cut).grade(parts[k], asked[k]) for k in ("check", "test"))
    out = {"questions": len(asked["test"]), "guessing": 10.0, "shared_words": {"check": tries, "cut": cut, "test": right(words)}, "gpt": [], "both": []}
    for f in sorted(HERE.glob("gpt?.pt")):
        net, tok = load(f)
        if "counting" not in out:
            pick = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["counting"]["pick"]
            simple = Counts([encode(tok, full(j)) for j in parts["train"]], pick["order"], len(tok.names), pick["off"])
            out["counting"] = right(chance_grade(lambda pairs: [simple.score(*p) for p in pairs], tok, parts["test"], asked["test"]))
        mix = best_mix(early, chance_grade(net.score, tok, parts["check"], asked["check"]), (0, 5, 10, 20, 40, 60, 80, 120, 160, 240))
        grades = chance_grade(net.score, tok, parts["test"], asked["test"])
        out["gpt"].append(right(grades))
        out["both"].append({"mix": mix, "test": right(together(words, grades, mix))})
        print(f.name, out["gpt"][-1], out["both"][-1], flush=True)
    if "--ready" in sys.argv:
        tries = {name: ready_grade(parts["check"], asked["check"], ask) for name, ask in (("plain", ""), ("asked", ASK))}
        way = max(tries, key=lambda k: right(tries[k]))
        mix = best_mix(early, tries[way], (0, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 1.5, 2, 4))
        grades = {name: ready_grade(parts["test"], asked["test"], ask) for name, ask in (("plain", ""), ("asked", ASK))}
        out["ready_made"] = {"check": {k: right(v) for k, v in tries.items()}, "pick": way, "test": {k: right(v) for k, v in grades.items()}, "with_words": {"mix": mix, "test": right(together(words, grades[way], mix))}}
    print(out)
    (HERE / "match.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
