"""The simple method: guess the next piece by counting what followed the last few pieces (Kneser-Ney)."""
from collections import defaultdict

import numpy as np


class Counts:
    def __init__(self, texts, order, size, off=0.75):
        """texts is a list of id lists. order 3 means: look at the last two pieces."""
        self.order, self.size, self.off = order, size, off
        grams = {tuple(t[max(0, i - order + 1):i + 1]) for t in texts for i in range(len(t))}
        full = defaultdict(int)
        for t in texts:
            for i in range(order - 1, len(t)):
                full[tuple(t[i - order + 1:i + 1])] += 1
        self.tables = [None] * (order + 1)
        self.tables[order] = self.table(full)
        level = set(full)
        for k in range(order - 1, 0, -1):  # shorter ones count how many different pieces came before, not how often
            seen = defaultdict(int)
            for g in level:
                seen[g[1:]] += 1
            for g in grams:  # the start of a text has nothing before it
                if len(g) == k and g not in seen:
                    seen[g] = 1
            self.tables[k] = self.table(seen)
            level = set(seen)
        self.cache = {}

    @staticmethod
    def table(grams):
        rows = defaultdict(lambda: ([], []))
        for g, n in grams.items():
            rows[g[:-1]][0].append(g[-1])
            rows[g[:-1]][1].append(n)
        return {k: (np.array(i), np.array(n, float)) for k, (i, n) in rows.items()}

    def next(self, past):
        """The chance of every piece, given the pieces so far."""
        past = tuple(past[-(self.order - 1):]) if self.order > 1 else ()
        if past in self.cache:
            return self.cache[past]
        p = np.full(self.size, 1 / self.size)
        for k in range(1, len(past) + 2):
            row = self.tables[k].get(past[len(past) - k + 1:])
            if row is None:
                break
            ids, n = row
            total = n.sum()
            p = p * (self.off * len(ids) / total)
            p[ids] += (n - self.off) / total
        if len(self.cache) < 60000:
            self.cache[past] = p
        return p

    def score(self, prompt, target):
        """For each piece of the target: log chance, and whether it was the first guess."""
        past, logs, hits = list(prompt), [], []
        for t in target:
            p = self.next(past)
            logs.append(np.log(p[t]))
            hits.append(int(p.argmax()) == t)
            past.append(t)
        return logs, hits
