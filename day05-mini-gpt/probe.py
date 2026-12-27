"""What does the GPT write? Does it copy, does the line fit the job, and does word order count?

  python probe.py ../data/onet            word order and copying
  python probe.py ../data/onet --ready    also asks a ready-made model if each line fits its job (needs Ollama)
"""
import json
import random
import re
import sys
from pathlib import Path

from counts import Counts
from jobs import head, read, split
from match import ASK, load, ready_grade, right
from train import encode, full, summary

HERE = Path(__file__).parent
SHOW = ("Budget Analysts", "Web Developers", "Bicycle Repairers")  # picked before anything was written


def halves(jobs, seed=0):
    """Guess the second half of a task from the first half: as written, with its words shuffled, or gone.
    The word right before the cut always stays in its place. Tasks under 8 words are skipped."""
    dice, out = random.Random(seed), {"as_written": [], "shuffled": [], "gone": []}
    for _, title, about, tasks in jobs:
        for w in (t.split(" ") for t in tasks):
            if len(w) < 8:
                continue
            cut = len(w) // 2
            first = [w[0][:1].lower() + w[0][1:], *w[1:cut - 1]]
            mixed = first
            while mixed == first:
                mixed = dice.sample(first, len(first))
            for name, words in (("as_written", first), ("shuffled", mixed), ("gone", [])):
                text = " ".join([*words, w[cut - 1]])
                out[name].append((head(title, about) + "- " + text[:1].upper() + text[1:], " " + " ".join(w[cut:]) + "\n"))
    return out


def plain(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


class Copied:
    """Finds the longest run of words in a line that also stands in something the GPT learned from."""

    def __init__(self, texts):
        self.known = {plain(t) for t in texts}
        self.text = " | ".join(["", *self.known, ""])

    def run(self, line):
        w, best, start = plain(line).split(), 0, 0
        for end in range(1, len(w) + 1):
            while start < end and f" {' '.join(w[start:end])} " not in self.text:
                start += 1
            best = max(best, end - start)
        return best

    def report(self, lines):
        runs, sizes = [self.run(x) for x in lines], [len(plain(x).split()) for x in lines]
        return {"lines": len(lines), "words_each": round(sum(sizes) / len(lines), 1), "longest_run": round(sum(runs) / len(lines), 2),
                "share_in_one_run": round(100 * sum(r / max(n, 1) for r, n in zip(runs, sizes)) / len(lines), 1),
                "run_of_8_or_more": round(100 * sum(r >= 8 for r in runs) / len(lines), 1), "exact_copy": round(100 * sum(plain(x) in self.known for x in lines) / len(lines), 1)}


def write_lines(net, tok, jobs, each=5, seed=0):
    """[(job number, line)], each written on its own after the job's title and description."""
    todo = [(i, tok.encode(head(j[1], j[2]) + "-")) for i, j in enumerate(jobs) for _ in range(each)]
    out = []
    for start in range(0, len(todo), 77):
        part = todo[start:start + 77]
        out += [(i, tok.decode(ids).strip()) for (i, _), ids in zip(part, net.write([p for _, p in part], stop=tok.ids["\n"], seed=seed + start))]
    return out


if __name__ == "__main__":
    parts = split(read(sys.argv[1]))
    copied = Copied([x for j in parts["train"] for x in (j[2], *j[3])])
    todo = halves(parts["test"])
    out = {"tasks_cut_in_half": len(todo["as_written"]), "order": {"counting": {}, "gpt": []}, "copying": {"real_tasks": copied.report([t for j in parts["test"] for t in j[3]]), "gpt": []}, "fits_the_job": {"gpt": []}, "examples": {}}
    dice = random.Random(0)
    for n, f in enumerate(sorted(HERE.glob("gpt?.pt"))):
        net, tok = load(f)
        cut = {k: [(tok.encode(a), tok.encode(b)) for a, b in v] for k, v in todo.items()}
        if not n:
            pick = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["counting"]["pick"] if (HERE / "results.json").exists() else {"order": 6, "off": 0.9}
            simple = Counts([encode(tok, full(j)) for j in parts["train"]], pick["order"], len(tok.names), pick["off"])
            out["order"]["counting"] = {k: summary(tok, v, [simple.score(*p) for p in v]) for k, v in cut.items()}
        out["order"]["gpt"].append({k: summary(tok, v, net.score(v)) for k, v in cut.items()})
        lines = write_lines(net, tok, parts["test"], seed=1000 * n)
        out["copying"]["gpt"].append(copied.report([x for _, x in lines]))
        if "--ready" in sys.argv:
            asked = [(x, [i, *dice.sample([k for k in range(len(parts["test"])) if k != i], 9)]) for i, x in lines]
            out["fits_the_job"]["gpt"].append(right(ready_grade(parts["test"], asked, ASK)))
        if not n:
            for i, j in enumerate(parts["test"]):
                if j[1] in SHOW:
                    out["examples"][j[1]] = [x for k, x in lines if k == i][:3]
        print(f.name, out["order"]["gpt"][-1], out["copying"]["gpt"][-1], out["fits_the_job"]["gpt"][-1:], flush=True)
    print(json.dumps(out, indent=1))
    (HERE / ("probe.json" if (HERE / "results.json").exists() else "quick.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
