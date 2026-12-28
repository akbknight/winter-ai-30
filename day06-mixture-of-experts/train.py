"""Train four kinds of GPT on job filings from the spring and test them on filings from the summer.

  python train.py ../data            about 80 minutes on an 8 GB graphics card
  python train.py ../data --quick    a tiny run that only shows the code works
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experts import Net
from filings import PARTS, ROOM, Lookup, Pieces, money, read, split

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KINDS = ("small", "experts", "random", "big")


def batches(ids, part, rows, seed):
    """Random filings. Ones of about the same length go together, so there is little padding."""
    dice, length = torch.Generator().manual_seed(seed), (part >= 0).sum(1)
    while True:
        for pool in torch.randperm(len(ids), generator=dice).to(ids.device).split(rows * 50):
            groups = pool[length[pool].argsort()].split(rows)
            for g in torch.randperm(len(groups), generator=dice):
                longest = int(length[groups[g]].max())
                yield ids[groups[g], :longest + 1]


@torch.no_grad()
def grade(net, ids, part, first_pay, rows=1024):
    """One pass over the filings: how surprised the net was by each part (in bits), whether it named the occupation, and the pay step it would guess."""
    net.eval()
    length = (part >= 0).sum(1)
    bits, named, guess = torch.zeros(len(ids), len(PARTS), device=ids.device), torch.zeros(len(ids), dtype=torch.bool, device=ids.device), torch.zeros(len(ids), dtype=torch.long, device=ids.device)
    for pick in length.argsort().split(rows):
        longest = int(length[pick].max())
        x, p = ids[pick, :longest + 1], part[pick, :longest]
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            chance = net(x[:, :-1])
        chance = chance.float().log_softmax(-1)
        right = x[:, 1:].clamp(min=0)
        surprise = -chance.gather(2, right[..., None])[..., 0] / math.log(2) * (p >= 0)
        bits[pick] = torch.zeros(len(pick), len(PARTS), device=ids.device).scatter_add_(1, p.clamp(min=0), surprise)
        named[pick] = ~((chance.argmax(-1) != right) & (p == PARTS.index("occupation"))).any(1)
        pay = chance[torch.arange(len(pick), device=ids.device), length[pick] - 1, first_pay:].softmax(-1)
        guess[pick] = (pay.cumsum(-1) < 0.5).sum(-1)  # the middle of what it thinks the pay could be
    return bits.cpu().numpy(), named.cpu().numpy(), guess.cpu().numpy()


def pay_miss(rows, guess):
    return np.abs(np.asarray(guess, dtype=float) / rows["pay"].to_numpy() - 1)


def summary(rows, bits, named, guess, new):
    """`new` marks the filings of employers that never came up in training."""
    miss = pay_miss(rows, money(guess))
    return {"bits": round(float(bits.sum(1).mean()), 3), "bits_by_part": {p: round(float(bits[:, i].mean()), 3) for i, p in enumerate(PARTS)},
            "occupation": round(100 * float(named.mean()), 2), "pay_miss": round(100 * float(np.median(miss)), 2),
            "new_employers": {"bits": round(float(bits[new].sum(1).mean()), 3), "occupation": round(100 * float(named[new].mean()), 2), "pay_miss": round(100 * float(np.median(miss[new])), 2)}}


def train(data, pieces, kind, seed=1, drop=0.1, steps=3000, rows=1024, top=2e-3, every=500, even=0.01, **shape):
    """Train until the steps run out, and keep the net that did best on the check filings."""
    torch.manual_seed(seed)
    net = Net(pieces.size, kind, ROOM, drop=drop, **shape).to(DEVICE)
    push = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.dim() > 1], "weight_decay": 0.1},
                              {"params": [p for p in net.parameters() if p.dim() < 2], "weight_decay": 0}], lr=top, betas=(0.9, 0.95))
    scale = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    feed, best, log, start = batches(*data["train"], rows, seed), None, [], time.time()
    for step in range(1, steps + 1):
        for g in push.param_groups:
            g["lr"] = top * min(step / 200, 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        net.train()
        x = next(feed)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            loss = F.cross_entropy(net(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), ignore_index=-1)
        total = loss + even * sum(m.uneven for m in net.mixtures if m.uneven is not None)
        push.zero_grad(set_to_none=True)
        scale.scale(total).backward()
        scale.unscale_(push)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scale.step(push)
        scale.update()
        if step % every == 0 or step == steps:
            bits = float(grade(net, *data["check"], pieces.pay)[0].sum(1).mean())
            uneven = [round(float(m.uneven.detach()), 2) for m in net.mixtures if m.uneven is not None]
            log.append({"step": step, "train_loss": round(loss.item(), 4), "check_bits": round(bits, 3), "uneven": uneven})
            print(f"  step {step}: loss {loss.item():.3f}, check {bits:.3f} bits, uneven {uneven}, {time.time() - start:.0f} s", flush=True)
            if best is None or bits < best[0]:
                best = bits, step, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best[2])
    every_weight, at_work = net.weights()
    return net, {"check_bits": round(best[0], 3), "best_step": best[1], "seconds": round(time.time() - start), "weights": every_weight, "at_work": at_work, "log": log}


def load(folder):
    rows = split(read(f"{folder}/filings_q3.parquet"), read(f"{folder}/filings_q4.parquet"))
    pieces = Pieces.learn(rows["train"])
    return rows, pieces, {k: tuple(torch.tensor(a, device=DEVICE) for a in pieces.encode(v)) for k, v in rows.items()}


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    rows, pieces, data = load(sys.argv[1])
    seen = set(rows["train"]["employer"])
    new = {k: np.array([e not in seen for e in rows[k]["employer"]]) for k in ("check", "test")}
    out = {"filings": {k: v.height for k, v in rows.items()}, "new_employers": {k: int(v.sum()) for k, v in new.items()}, "pieces": pieces.size,
           "pieces_read": {k: int((p >= 0).sum()) for k, (_, p) in data.items()}, "device": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu"}
    print(out, flush=True)

    tries = []
    for least in (1, 2, 3, 5, 10):
        simple = Lookup(rows["train"], least)
        tries.append({"least": least, "occupation": round(100 * float((simple.guess(rows["check"], "occupation") == rows["check"]["occupation"]).mean()), 2),
                      "pay_miss": round(100 * float(np.median(pay_miss(rows["check"], simple.guess(rows["check"], "pay")))), 2)})
    use = {"occupation": max(tries, key=lambda t: t["occupation"])["least"], "pay": min(tries, key=lambda t: t["pay_miss"])["least"]}
    named = (Lookup(rows["train"], use["occupation"]).guess(rows["test"], "occupation") == rows["test"]["occupation"]).to_numpy()
    miss = pay_miss(rows["test"], Lookup(rows["train"], use["pay"]).guess(rows["test"], "pay"))
    out["lookup"] = {"tries": tries, "use": use, "occupation": round(100 * float(named.mean()), 2), "pay_miss": round(100 * float(np.median(miss)), 2),
                     "new_employers": {"occupation": round(100 * float(named[new["test"]].mean()), 2), "pay_miss": round(100 * float(np.median(miss[new["test"]])), 2)}}
    print("lookup", out["lookup"], flush=True)

    short = {"steps": 40, "every": 20, "rows": 64, "width": 32, "layers": 2} if quick else {}
    if quick:
        data = {k: tuple(a[:2000] for a in v) for k, v in data.items()}
        rows, new = {k: v.head(2000) for k, v in rows.items()}, {k: v[:2000] for k, v in new.items()}
    out["nets"] = {}
    for kind in KINDS:
        tried = {}
        for drop in (0.1,) if quick else (0.0, 0.1):
            print(kind, "dropout", drop, flush=True)
            tried[drop] = train(data, pieces, kind, seed=0, drop=drop, **short)[1]["check_bits"]
        drop, runs = min(tried, key=tried.get), []
        for seed in range(1, 2 if quick else 4):
            print(kind, "final run", seed, "with dropout", drop, flush=True)
            net, info = train(data, pieces, kind, seed=seed, drop=drop, **short)
            torch.save({"net": net.state_dict(), "kind": kind, "drop": drop, "shape": {k: v for k, v in short.items() if k in ("width", "layers")}, "merges": list(pieces.tok.merges)}, HERE / f"{'quick-' if quick else ''}{kind}{seed}.pt")
            runs.append({**info, "test": summary(rows["test"], *grade(net, *data["test"], pieces.pay), new["test"])})
            print({k: v for k, v in runs[-1].items() if k != "log"}, flush=True)
        out["nets"][kind] = {"check_by_dropout": tried, "drop": drop, "runs": runs}
        (HERE / ("quick.json" if quick else "results.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
