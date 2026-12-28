"""The strong simple method: one weight for each word and each answer, added up. No word order beyond pairs, no layers.

  python words.py ../data    about 11 minutes without a graphics card
"""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from filings import STEPS, money, read, split, step_of
from train import DEVICE, pay_miss

HERE = Path(__file__).parent
WORD = re.compile(r"[a-z0-9+#]+")


def marks(title, employer, city, occupation=None):
    """The words of a filing, marked with the part they came from, the pairs of words in the title, and the whole names."""
    words = WORD.findall(title)
    out = [f"title {w}" for w in words] + [f"title {a} {b}" for a, b in zip(words, words[1:])] + [f"employer {w}" for w in WORD.findall(employer)]
    out += [f"title = {title}", f"employer = {employer}", f"city = {city}", f"state = {city[-2:]}"]
    return list(dict.fromkeys(out + ([f"occupation = {occupation}"] if occupation else [])))


def bags(rows, number, with_occupation):
    """The numbers of each filing's marks, one line per filing, 0 where there is nothing. Marks that aren't in `number` are left out."""
    columns = ["title", "employer", "city"] + (["occupation"] if with_occupation else [])
    lines = [[number[m] for m in marks(*row) if m in number] for row in rows.select(columns).iter_rows()]
    out = np.zeros((len(lines), max(map(len, lines))), np.int64)
    for i, line in enumerate(lines):
        out[i, :len(line)] = line
    return torch.tensor(out, device=DEVICE)


class Words(nn.Module):
    def __init__(self, marks, answers):
        super().__init__()
        self.weight, self.usual = nn.EmbeddingBag(marks + 1, answers, mode="sum", padding_idx=0), nn.Parameter(torch.zeros(answers))
        nn.init.zeros_(self.weight.weight)

    def forward(self, bag):
        return self.weight(bag) + self.usual


@torch.no_grad()
def scores(model, x):
    return torch.cat([model(b) for b in x.split(4096)])


def fit(x, y, answers, size, grade, lr, rounds=12, rows=1024, seed=0):
    """Go over the filings until the check filings stop getting better, and keep the best round. `grade` gives a number where higher is better."""
    dice, model, best = torch.Generator().manual_seed(seed), Words(size, answers).to(DEVICE), None
    push = torch.optim.Adam(model.parameters(), lr=lr)
    for r in range(1, rounds + 1):
        for pick in torch.randperm(len(x), generator=dice).to(x.device).split(rows):
            loss = F.cross_entropy(model(x[pick]), y[pick])
            push.zero_grad()
            loss.backward()
            push.step()
        now = grade(model)
        if best is None or now > best[0]:
            best = now, r, {k: v.clone() for k, v in model.state_dict().items()}
        elif r >= best[1] + 2:
            break
    model.load_state_dict(best[2])
    return model, best[0], best[1]


def middle(score):
    """The pay step in the middle of what the model thinks is likely, worked out the same way as for the nets."""
    return (score.softmax(-1).cumsum(-1) < 0.5).sum(-1).cpu().numpy()


if __name__ == "__main__":
    start, rows = time.time(), split(read(f"{sys.argv[1]}/filings_q3.parquet"), read(f"{sys.argv[1]}/filings_q4.parquet"))
    seen = set(rows["train"]["employer"])
    new = np.array([e not in seen for e in rows["test"]["employer"]])
    names = sorted(rows["train"]["occupation"].unique())
    place = {n: i for i, n in enumerate(names)}
    truth = {k: np.array([place.get(o, -1) for o in v["occupation"]]) for k, v in rows.items()}
    out = {}
    for goal in ("occupation", "pay"):
        with_occupation = goal == "pay"  # the nets have read the occupation too by the time they get to the pay
        columns = ["title", "employer", "city"] + (["occupation"] if with_occupation else [])
        times = Counter(m for row in rows["train"].select(columns).iter_rows() for m in marks(*row))
        number = {m: i for i, m in enumerate((m for m, n in times.items() if n >= 2), 1)}
        x = {k: bags(v, number, with_occupation) for k, v in rows.items()}
        if goal == "occupation":
            y, answers = torch.tensor(truth["train"], device=DEVICE), len(names)
            right = lambda model, part: scores(model, x[part]).argmax(-1).cpu().numpy() == truth[part]  # noqa: E731
            grade = lambda model: float(right(model, "check").mean())  # noqa: E731
        else:
            y, answers = torch.tensor(step_of(rows["train"]["pay"]), device=DEVICE), STEPS
            miss = lambda model, part: pay_miss(rows[part], money(middle(scores(model, x[part]))))  # noqa: E731
            grade = lambda model: -float(np.median(miss(model, "check")))  # noqa: E731
        tries = []
        for lr in (0.001, 0.003, 0.01):
            model, score, rounds = fit(x["train"], y, answers, len(number), grade, lr)
            tries.append((score, lr, rounds, model))
            print(goal, "learning rate", lr, "check", round(100 * abs(score), 2), "after", rounds, "rounds,", round(time.time() - start), "s", flush=True)
        score, lr, rounds, model = max(tries, key=lambda t: t[0])
        out[goal] = {"marks": len(number), "weights": len(number) * answers, "lr": lr, "rounds": rounds, "check_by_lr": {t[1]: round(100 * abs(t[0]), 2) for t in tries}}
        if goal == "occupation":
            hit = right(model, "test")
            out[goal].update(test=round(100 * float(hit.mean()), 2), new_employers=round(100 * float(hit[new].mean()), 2))
        else:
            off = miss(model, "test")
            out[goal].update(test=round(100 * float(np.median(off)), 2), new_employers=round(100 * float(np.median(off[new])), 2))
        print(goal, out[goal], flush=True)
    (HERE / "words.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
