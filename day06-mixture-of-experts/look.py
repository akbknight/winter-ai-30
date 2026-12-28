"""What did the experts end up doing? Opens the trained nets and counts who worked on what, on filings they never saw.

  python look.py ../data            after train.py, about 3 minutes on a graphics card
  python look.py ../data --quick    after train.py --quick, only to see the code work
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experts import Net
from filings import PARTS, ROOM
from train import DEVICE, grade, load

HERE = Path(__file__).parent


def open_net(name, pieces):
    saved = torch.load(HERE / f"{name}.pt", map_location=DEVICE, weights_only=True)
    net = Net(pieces.size, saved["kind"], ROOM, drop=saved["drop"], **saved["shape"]).to(DEVICE)
    net.load_state_dict(saved["net"])
    return net.eval()


@torch.no_grad()
def watch(net, ids, part, rows=1024):
    """The experts that worked on each piece, the one that counted most first: (layer, piece, pick). Only pieces with something after them."""
    seen = []
    for x, p in zip(ids.split(rows), part.split(rows)):
        net(x[:, :-1])
        has_next = (p >= 0)[x[:, :-1] >= 0]
        seen.append(torch.stack([m.who[has_next] for m in net.mixtures]))
    return torch.cat(seen, 1).cpu().numpy()


def shares(who, part, count):
    """How the work on each part of a filing is split: (part, expert), every row adds up to 1."""
    table = np.zeros((len(PARTS), count))
    for pick in who.T:
        np.add.at(table, (part, pick), 1)
    return table / np.maximum(table.sum(1, keepdims=True), 1)


def name_it(who, clue, learn):
    """How often you can name a piece's first expert when all you know is the clue. `learn` marks the pieces the table is made from."""
    count = who.max() + 1
    table = np.zeros((clue.max() + 1, count), int)
    np.add.at(table, (clue[learn], who[learn]), 1)
    usual = table.sum(0).argmax()
    guess = np.where(table.sum(1) > 0, table.argmax(1), usual)[clue[~learn]]
    return float((guess == who[~learn]).mean())


def send_home(net, ids, part, first_pay):
    """Bits lost on each part of a filing when one expert is away and the next best one steps in: (layer, expert, part)."""
    everyone = grade(net, ids, part, first_pay)[0].mean(0)
    lost = np.zeros((len(net.mixtures), net.mixtures[0].count, len(PARTS)))
    for layer, m in enumerate(net.mixtures):
        for expert in range(m.count):
            m.away = [expert]
            lost[layer, expert] = grade(net, ids, part, first_pay)[0].mean(0) - everyone
        m.away = []
    return everyone, lost


def favorites(who, piece, name, count, least=200, top=8):
    """For each expert: the pieces it gets most often, out of all the times they came up."""
    table = np.zeros((piece.max() + 1, count))
    for pick in who.T:
        np.add.at(table, (piece, pick), 1)
    times = table.sum(1) / who.shape[1]
    often = np.divide(table, times[:, None], out=np.zeros_like(table), where=times[:, None] >= least)
    return [[[name(int(i)), round(100 * float(often[i, e]))] for i in np.argsort(-often[:, e], kind="stable")[:top]] for e in range(count)]


if __name__ == "__main__":
    quick, rows, pieces, data = "--quick" in sys.argv, *load(sys.argv[1])
    pick = np.sort(np.random.default_rng(0).choice(rows["test"].height, 2_000 if quick else 20_000, replace=False))
    ids, part = (a[torch.tensor(pick, device=DEVICE)] for a in data["test"])
    here = (part >= 0).cpu().numpy()
    filing, _ = np.nonzero(here)
    x, p = ids[:, :-1].cpu().numpy()[here], part.cpu().numpy()[here]
    job = np.unique(rows["test"]["occupation"].to_numpy()[pick], return_inverse=True)[1][filing]
    clues = {"nothing": np.zeros_like(p), "the kind of job": job, "the part of the filing": p, "the piece": x}
    learn = filing < len(pick) // 2  # the first half of these filings makes the tables, the second half tests them

    out = {"filings": len(pick), "pieces": len(p), "parts": {n: int((p == i).sum()) for i, n in enumerate(PARTS)}, "runs": [], "seen_before": {}}
    for keys in (["title", "employer", "city"], ["title", "employer"], ["title"], ["employer"]):  # how many later filings repeat an earlier one
        known = set(rows["train"].select(keys).iter_rows())
        out["seen_before"][" + ".join(keys)] = round(100 * float(np.mean([k in known for k in rows["test"].select(keys).iter_rows()])), 1)
    print("test filings that came up in training", out["seen_before"], flush=True)
    for name in ("quick-experts1",) if quick else ("experts1", "experts2", "experts3"):
        net = open_net(name, pieces)
        who, (everyone, lost) = watch(net, ids, part), send_home(net, ids, part, pieces.pay)
        count = net.mixtures[0].count
        out["runs"].append({
            "shares": [np.round(100 * shares(w, p, count), 1).tolist() for w in who],
            "name_it": {k: [round(100 * name_it(w[:, 0], c, learn), 1) for w in who] for k, c in clues.items()},
            "bits": np.round(everyone, 3).tolist(), "lost": np.round(lost, 3).tolist(),
            "favorites": [favorites(w, x, pieces.name, count) for w in who]})
        print(name, json.dumps(out["runs"][-1]["name_it"]), flush=True)
        for layer in range(len(who)):
            print(f"  layer {layer + 1}, share of each part's work by expert:")
            for i, n in enumerate(PARTS):
                print(f"    {n:<11}" + "".join(f"{v:6.1f}" for v in out["runs"][-1]["shares"][layer][i]))
            for e in range(count):
                print(f"    without {e + 1}: " + ", ".join(f"{n} {lost[layer, e, i]:+.2f}" for i, n in enumerate(PARTS)) + " | " + " ".join(f"{n!r}" for n, _ in out["runs"][-1]["favorites"][layer][e]))
    (HERE / ("quick-look.json" if quick else "look.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
