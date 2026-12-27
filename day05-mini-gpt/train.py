"""Pick the settings on the check jobs, train three small GPTs, and test them on jobs none of them has seen.

  python train.py ../data/onet            about 35 minutes on an 8 GB graphics card
  python train.py ../data/onet --quick    a tiny run that only shows the code works
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from counts import Counts
from gpt import GPT
from jobs import END, Tokenizer, head, line, read, split

HERE = Path(__file__).parent
SIZE, ROOM = 2000, 256
BLANK = "# \n\n"  # stands in for the title and description when the net has to guess without them
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def full(job):
    _, title, about, tasks = job
    return head(title, about) + "".join(map(line, tasks)) + END


def encode(tok, text):
    return tok.encode(text.removesuffix(END)) + ([0] if text.endswith(END) else [])


def pairs(tok, jobs, prompt=lambda job: head(job[1], job[2])):
    """Every task on its own, after the title and description of its job."""
    return [(tok.encode(prompt(j)), tok.encode(line(t))) for j in jobs for t in j[3]]


def summary(tok, todo, scored):
    """First guesses that were right, and bits per letter (lower is better)."""
    letters = sum(len(tok.decode(t)) for _, t in todo)
    logs, hits = [x for s in scored for x in s[0]], [x for s in scored for x in s[1]]
    return {"right": round(100 * sum(hits) / len(hits), 2), "bits": round(float(-sum(logs)) / math.log(2) / letters, 4)}


def batches(tok, jobs, rows, dice):
    """Random jobs with their tasks in a new order each time. One in ten comes without its title."""
    heads = [tok.encode(head(j[1], j[2])) for j in jobs]
    lines = [[tok.encode(line(t)) for t in j[3]] for j in jobs]
    weights, blank = [len(x) for x in lines], tok.encode(BLANK)
    while True:
        out = []
        for i in dice.choices(range(len(jobs)), weights, k=rows):
            row = list(blank if dice.random() < 0.1 else heads[i])
            for t in dice.sample(lines[i], len(lines[i])):
                row += t
                if len(row) > ROOM:
                    break
            row = (row + [0])[:ROOM + 1]
            out.append(row + [-1] * (ROOM + 1 - len(row)))
        ids = torch.tensor(out, device=DEVICE)
        yield ids[:, :-1].clamp(min=0), ids[:, 1:]


def train(tok, parts, seed=0, width=256, layers=4, heads=4, drop=0.3, steps=3000, rows=64, top=1e-3, every=250, say=True):
    """Train until the steps run out, and keep the net that did best on the check jobs."""
    torch.manual_seed(seed)
    net = GPT(len(tok.names), ROOM, width, heads, layers, drop).to(DEVICE)
    decay = [p for p in net.parameters() if p.dim() > 1]
    push = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": [p for p in net.parameters() if p.dim() < 2], "weight_decay": 0}], lr=top, betas=(0.9, 0.95))
    scale = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    feed, check = batches(tok, parts["train"], rows, random.Random(seed)), pairs(tok, parts["check"])
    best, log, start = None, [], time.time()
    for step in range(1, steps + 1):
        rate = top * min(step / 100, 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in push.param_groups:
            g["lr"] = rate
        net.train()
        x, y = next(feed)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten(), ignore_index=-1)
        push.zero_grad(set_to_none=True)
        scale.scale(loss).backward()
        scale.unscale_(push)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scale.step(push)
        scale.update()
        if step % every == 0 or step == steps:
            now = {"step": step, "train_loss": round(loss.item(), 3), **summary(tok, check, net.score(check))}
            log.append(now)
            if say:
                print(f"  step {step}: loss {now['train_loss']}, check {now['bits']} bits, {now['right']}% right, {time.time() - start:.0f} s", flush=True)
            if best is None or now["bits"] < best[0]["bits"]:
                best = now, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best[1])
    return net, {"best": best[0], "log": log, "seconds": round(time.time() - start), "weights": sum(p.numel() for p in net.parameters())}


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    parts = split(read(sys.argv[1]))
    text = [full(j) for j in parts["train"]]
    tok = Tokenizer.learn("\n".join(t.removesuffix(END) for t in text), SIZE)
    out = {"jobs": {k: len(v) for k, v in parts.items()}, "tasks": {k: sum(len(j[3]) for j in v) for k, v in parts.items()},
           "letters": {k: sum(len(line(t)) for j in v for t in j[3]) for k, v in parts.items()}, "pieces": len(tok.names), "device": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu"}
    print(out, flush=True)
    check, test = pairs(tok, parts["check"]), pairs(tok, parts["test"])

    learned = [encode(tok, t) for t in text]
    tries = []
    for order in (2, 3, 4, 5, 6, 7):
        for off in (0.75, 0.85, 0.9, 0.95):
            simple = Counts(learned, order, len(tok.names), off)
            tries.append({"order": order, "off": off, **summary(tok, check, [simple.score(*p) for p in check])})
            print("counting", tries[-1], flush=True)
    pick = min(tries, key=lambda t: t["bits"])
    simple = Counts(learned, pick["order"], len(tok.names), pick["off"])
    out["counting"] = {"tries": tries, "pick": pick, "test": summary(tok, test, [simple.score(*p) for p in test])}

    grid = [{"width": 64, "layers": 2, "steps": 60, "every": 30, "rows": 16}] if quick else [
        {"width": 128, "layers": 4, "drop": 0.1}, {"width": 256, "layers": 4, "drop": 0.2}, {"width": 256, "layers": 4, "drop": 0.4}, {"width": 384, "layers": 6, "heads": 6, "drop": 0.4}, {"width": 256, "layers": 1, "drop": 0.2}]
    tried = []
    for s in grid:
        print("GPT", s, flush=True)
        tried.append({**s, **{k: v for k, v in train(tok, parts, **s)[1].items() if k != "log"}})
    keep = {k: v for k, v in min(tried, key=lambda t: t["best"]["bits"]).items() if k not in ("best", "seconds", "weights")}
    runs = []
    for seed in range(1 if quick else 3):
        print("final GPT", keep, "run", seed + 1, flush=True)
        net, info = train(tok, parts, seed=seed + 1, **keep)
        torch.save({"net": net.state_dict(), "settings": keep, "merges": list(tok.merges)}, HERE / f"gpt{seed + 1}.pt")
        about = {"test": summary(tok, test, net.score(test))}
        for name, prompt in {"title_only": lambda j: head(j[1], ""), "nothing": lambda j: BLANK}.items():
            p = pairs(tok, parts["test"], prompt)
            about[name] = summary(tok, p, net.score(p))
        runs.append({**info, **about})
        print({k: v for k, v in runs[-1].items() if k != "log"}, flush=True)
    out["gpt"] = {"tries": tried, "settings": keep, "runs": runs}
    (HERE / ("quick.json" if quick else "results.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
