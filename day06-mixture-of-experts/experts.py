"""Day 5's GPT with the net inside each layer swapped for a mixture of experts."""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(str(Path(__file__).parent.parent / "day05-mini-gpt"))
from gpt import GPT  # noqa: E402


class Experts(nn.Module):
    """Several small nets and a router. The router grades every net for a piece, the best `pick` work on it, and their
    answers are added up by their share of the grades. The other nets do nothing for that piece.

    With a `chart` there is no router: a random list, made once, says which nets get which piece.
    """

    def __init__(self, width, hidden, count=8, pick=2, chart=None):
        super().__init__()
        self.count, self.pick, self.away = count, pick, []
        self.weight1, self.bias1 = nn.Parameter(torch.randn(count, width, hidden) * 0.02), nn.Parameter(torch.zeros(count, 1, hidden))
        self.weight2, self.bias2 = nn.Parameter(torch.randn(count, hidden, width) * 0.02), nn.Parameter(torch.zeros(count, 1, width))
        if chart is None:
            self.router = nn.Linear(width, count, bias=False)
            nn.init.normal_(self.router.weight, std=0.02)
        self.register_buffer("chart", chart)
        self.real = self.ids = None  # set by Net: where the pieces are (the rest is padding), and which pieces they are
        self.who = self.load = self.uneven = None  # who got each piece, how many each expert got, and how unevenly

    def alone(self, i, x):
        """What expert number i says about x."""
        return F.gelu(x @ self.weight1[i] + self.bias1[i]) @ self.weight2[i] + self.bias2[i]

    def choose(self, x):
        """For each piece: the experts that get it, and how much each one counts."""
        if self.chart is not None:
            return self.chart[self.ids], torch.full((len(x), self.pick), 1 / self.pick, device=x.device)
        grade = self.router(x).float()
        if self.away:  # look.py sends an expert home to see what goes wrong without it
            grade[:, self.away] = -math.inf
        best, who = grade.topk(self.pick)
        if self.training:  # 1 when everyone gets the same amount, up to count / pick when only `pick` of them ever work
            self.uneven = self.count * (self.count_up(who) / who.numel() * grade.softmax(-1).mean(0)).sum()
        return who, best.softmax(-1)

    def count_up(self, who):
        return torch.zeros(self.count, device=who.device).index_add_(0, who.flatten(), torch.ones(who.numel(), device=who.device))

    def forward(self, x):
        flat = x.flatten(0, 1)
        todo = flat[self.real]
        self.who, share = self.choose(todo)
        # Give every expert its own row of a box and line up its pieces there, so the graphics card can run all the experts at once.
        expert, order = self.who.flatten().sort(stable=True)
        piece, self.load = order // self.pick, self.count_up(expert).long()
        place = torch.arange(len(order), device=x.device) - (self.load.cumsum(0) - self.load)[expert]
        box = todo.new_zeros(self.count, int(self.load.max()), x.shape[-1]).index_put((expert, place), todo[piece])
        box = torch.baddbmm(self.bias2, F.gelu(torch.baddbmm(self.bias1, box, self.weight1)), self.weight2)
        answer = box[expert, place] * share.flatten()[order, None]
        return torch.zeros_like(flat).index_add(0, self.real[piece], answer.to(flat.dtype)).view_as(x)


class Net(GPT):
    """kind: "small" is the plain GPT, "big" has four times the net in each layer, "experts" has as many weights as "big" and
    uses as many per piece as "small", and "random" is "experts" without a router."""

    def __init__(self, size, kind, room, width=128, heads=4, layers=4, drop=0.1, count=8, pick=2):
        super().__init__(size, room, width, heads, layers, drop)
        self.kind, hidden, last = kind, 4 * width, 0.02 / math.sqrt(2 * layers)  # each layer adds to the one before, so start small
        for layer in self.layers:
            if kind in ("experts", "random"):
                chart = torch.stack([torch.randperm(count)[:pick] for _ in range(size)]) if kind == "random" else None
                layer.think = Experts(width, hidden // pick, count, pick, chart)
                nn.init.normal_(layer.think.weight2, std=last)
            elif kind == "big":
                layer.think = nn.Sequential(nn.Linear(width, hidden * count // pick), nn.GELU(), nn.Linear(hidden * count // pick, width))
                nn.init.normal_(layer.think[0].weight, std=0.02), nn.init.zeros_(layer.think[0].bias)
                nn.init.normal_(layer.think[2].weight, std=last), nn.init.zeros_(layer.think[2].bias)

    @property
    def mixtures(self):
        return [layer.think for layer in self.layers if isinstance(layer.think, Experts)]

    def forward(self, ids):
        if self.mixtures:
            real = (ids.flatten() >= 0).nonzero()[:, 0]
            for m in self.mixtures:
                m.real, m.ids = real, ids.flatten()[real]
        return super().forward(ids.clamp(min=0))

    def weights(self):
        """(all of them, the ones that work on each piece)"""
        every = sum(p.numel() for p in self.parameters())
        idle = sum(p.numel() * (m.count - m.pick) // m.count for m in self.mixtures for p in (m.weight1, m.bias1, m.weight2, m.bias2))
        return every, every - idle
