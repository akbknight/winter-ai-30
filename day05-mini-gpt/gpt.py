"""A small GPT. The attention is day 4's layer with one change: a piece can only look back."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, width, heads, room, drop):
        super().__init__()
        self.heads = heads
        self.ask, self.out = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.drop = nn.Dropout(drop)
        self.register_buffer("back", torch.ones(room, room, dtype=torch.bool).tril(), persistent=False)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (y.view(batch, length, self.heads, -1).transpose(1, 2) for y in self.ask(x).split(width, 2))
        fit = q @ k.transpose(2, 3) / math.sqrt(width // self.heads)
        share = fit.masked_fill(~self.back[:length, :length], -math.inf).softmax(-1)
        return self.out((self.drop(share) @ v).transpose(1, 2).reshape(batch, length, width))


class Layer(nn.Module):
    def __init__(self, width, heads, room, drop):
        super().__init__()
        self.calm1, self.look = nn.LayerNorm(width), Attention(width, heads, room, drop)
        self.calm2, self.think = nn.LayerNorm(width), nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x + self.drop(self.look(self.calm1(x)))
        return x + self.drop(self.think(self.calm2(x)))


class GPT(nn.Module):
    def __init__(self, size, room=256, width=256, heads=4, layers=4, drop=0.3):
        super().__init__()
        self.room = room
        self.piece, self.place = nn.Embedding(size, width), nn.Embedding(room, width)
        self.drop = nn.Dropout(drop)
        self.layers = nn.ModuleList(Layer(width, heads, room, drop) for _ in range(layers))
        self.calm = nn.LayerNorm(width)
        for p in self.modules():
            if isinstance(p, (nn.Linear, nn.Embedding)):
                nn.init.normal_(p.weight, std=0.02)
                if getattr(p, "bias", None) is not None:
                    nn.init.zeros_(p.bias)
        for layer in self.layers:  # each layer adds to the last, so start them small
            nn.init.normal_(layer.look.out.weight, std=0.02 / math.sqrt(2 * layers))
            nn.init.normal_(layer.think[2].weight, std=0.02 / math.sqrt(2 * layers))

    def forward(self, ids):
        x = self.drop(self.piece(ids) + self.place(torch.arange(ids.shape[1], device=ids.device)))
        for layer in self.layers:
            x = layer(x)
        return F.linear(self.calm(x), self.piece.weight)  # the same vectors read the pieces and name them

    @torch.no_grad()
    def score(self, pairs, batch=64):
        """For each (prompt, target): the log chance of every target piece, and whether it was the first guess."""
        self.eval()
        device, out = self.piece.weight.device, [None] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for start in range(0, len(order), batch):
            chunk = order[start:start + batch]
            rows = [(list(pairs[i][0]) + list(pairs[i][1]))[-self.room - 1:] for i in chunk]
            longest = max(map(len, rows))
            ids = torch.tensor([r + [0] * (longest - len(r)) for r in rows], device=device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = self(ids[:, :-1])
            right = -F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:], reduction="none").cpu()
            first = (logits.argmax(-1) == ids[:, 1:]).cpu()
            for row, i in enumerate(chunk):
                a, b = len(rows[row]) - 1 - len(pairs[i][1]), len(rows[row]) - 1
                out[i] = right[row, max(a, 0):b].tolist(), first[row, max(a, 0):b].tolist()
        return out

    @torch.no_grad()
    def write(self, prompts, stop, longest=80, heat=0.8, top=40, seed=0):
        """Continue each prompt until the stop piece. Works on many at once."""
        self.eval()
        device = self.piece.weight.device
        dice = torch.Generator(device=device).manual_seed(seed)
        out = [[] for _ in prompts]
        live = [i for i in range(len(prompts))]
        while live and longest:
            longest -= 1
            rows = [(list(prompts[i]) + out[i])[-self.room:] for i in live]
            width = max(map(len, rows))
            logits = self(torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device))
            last = logits[torch.arange(len(rows)), torch.tensor([len(r) - 1 for r in rows], device=device)].float() / heat
            edge = last.topk(top).values[:, -1:]
            picks = torch.multinomial(last.masked_fill(last < edge, -math.inf).softmax(-1), 1, generator=dice)[:, 0].tolist()
            for i, p in zip(list(live), picks):
                out[i].append(p)
                if p == stop:
                    live.remove(i)
        return out
