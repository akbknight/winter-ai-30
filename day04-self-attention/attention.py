"""Self-attention written by hand in numpy: forward pass and backpropagation.

Each word in a job title looks at every word in it, decides how much each one counts, and adds that mix to its own vector.
With heads=0 that step is left out, and the net just averages the word vectors. That is the model attention has to beat.
"""
import numpy as np
from scipy.sparse import csr_matrix


def softmax(scores):
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))  # subtracting the largest score keeps exp() from overflowing
    return e / e.sum(axis=-1, keepdims=True)


def flat(x):
    return x.reshape(-1, x.shape[-1])


def times(x, weights):
    """x @ weights, with all the words in one big table. Much faster than one small product per title."""
    return (flat(x) @ weights).reshape(*x.shape[:-1], -1)


def split(x, heads):
    """Give each head its own slice: (titles, words, size) becomes (titles, heads, words, size / heads)."""
    return x.reshape(*x.shape[:2], heads, -1).swapaxes(1, 2)


def join(x):
    """Undo split."""
    return x.swapaxes(1, 2).reshape(x.shape[0], x.shape[2], -1)


def attend(X, real, p, heads):
    """One attention layer. X has one vector per word: (titles, words, size). `real` is False where a short title was padded."""
    q, k, v = (split(times(X, p[name]), heads) for name in ("query", "key", "value"))
    scores = q @ k.swapaxes(-1, -2) / k.shape[-1] ** 0.5  # how well each word's query fits each word's key
    look = softmax(np.where(real[:, None, None, :], scores, -np.inf))  # shares that add up to 1, and none for padding
    mix = join(look @ v)
    return X + times(mix, p["out"]), (X, q, k, v, look, mix)


def attend_back(dY, cache, p, heads):
    """The slope of the loss for the word vectors that went in and for the four weight tables."""
    X, q, k, v, look, mix = cache
    d_mix = split(times(dY, p["out"].T), heads)
    d_look = d_mix @ v.swapaxes(-1, -2)
    d_scores = look * (d_look - (look * d_look).sum(axis=-1, keepdims=True)) / k.shape[-1] ** 0.5  # back through softmax
    grads, dX = {"out": flat(mix).T @ flat(dY)}, dY.copy()  # each word also keeps its own vector, so dY passes straight through
    for name, d in (("query", d_scores @ k), ("key", d_scores.swapaxes(-1, -2) @ q), ("value", look.swapaxes(-1, -2) @ d_mix)):
        d = join(d)
        grads[name] = flat(X).T @ flat(d)
        dX += times(d, p[name].T)
    return dX, grads


def pile(rows, index, size):
    """Add up the rows that share an index."""
    return csr_matrix((np.ones(len(index), rows.dtype), (index, np.arange(len(index)))), shape=(size, len(index))) @ rows


class TitleNet:
    """Word vectors, then attention (or nothing), then their average, then one hidden layer and softmax.

    `table` says what each word is made of: one sparse row per word, one column per part. Titles come in as two grids of
    whole numbers, `word` (a row of `table`, or -1 for padding) and `place` (where the word stands).
    """

    def __init__(self, table, places, classes, size=64, heads=4, hidden=128, seed=0, dtype=np.float32):
        self.rng = np.random.default_rng(seed)
        self.table, self.heads = table.astype(dtype).tocsr(), heads
        draw = lambda spread, *shape: self.rng.normal(0, spread, shape)  # noqa: E731
        start = {"embed": draw(0.1, table.shape[1], size), "place": draw(0.1, places, size),
                 "W1": draw(size ** -0.5, size, hidden), "b1": np.zeros(hidden), "W2": draw(hidden ** -0.5, hidden, classes), "b2": np.zeros(classes)}
        if heads:  # drawn last, so both models start from the same words and the same hidden layer
            start |= {name: draw(size ** -0.5, size, size) for name in ("query", "key", "value", "out")}
        self.p = {k: v.astype(dtype) for k, v in start.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}  # Adam: running mean of each gradient
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}  # Adam: running mean of its square
        self.t = 0

    def forward(self, word, place, drop=0.0):
        """Class probabilities, plus what backward() needs."""
        p, real = self.p, word >= 0
        which, where = np.unique(word[real], return_inverse=True)
        part = self.table[which]
        cols, spot = np.unique(part.indices, return_inverse=True)  # only touch the vectors this batch uses
        part = csr_matrix((part.data, spot, part.indptr), shape=(len(which), len(cols)))
        X = np.zeros((*word.shape, p["embed"].shape[1]), p["embed"].dtype)
        X[real] = (part @ p["embed"][cols])[where] + p["place"][place[real]]
        Y, look = attend(X, real, p, self.heads) if self.heads else (X, None)
        share = (real / real.sum(axis=1, keepdims=True)).astype(X.dtype)[..., None]
        average = (Y * share).sum(axis=1)
        z = average @ p["W1"] + p["b1"]
        on = (z > 0).astype(z.dtype)  # ReLU
        if drop:
            on *= (self.rng.random(z.shape) >= drop) / (1 - drop)  # dropout: switch off random units while training
        a = z * on
        return softmax(a @ p["W2"] + p["b2"]), (real, place, where, part, cols, look, share, average, on, a)

    def backward(self, probs, y, cache):
        """Gradient of the average cross-entropy loss. For the word vectors, only the rows in `cols`."""
        p = self.p
        real, place, where, part, cols, look, share, average, on, a = cache
        d = probs.copy()
        d[np.arange(len(y)), y] -= 1  # softmax and cross-entropy together: guess minus truth
        d /= len(y)
        back = (d @ p["W2"].T) * on
        grads = {"W2": a.T @ d, "b2": d.sum(axis=0), "W1": average.T @ back, "b1": back.sum(axis=0)}
        dX = (back @ p["W1"].T)[:, None, :] * share  # the average hands every word an equal share
        if self.heads:
            dX, more = attend_back(dX, look, p, self.heads)
            grads |= more
        per_word = dX[real]
        grads["place"] = pile(per_word, place[real], len(p["place"]))
        grads["embed"] = part.T @ pile(per_word, where, part.shape[0])
        return grads, cols

    def step(self, grads, cols, lr):
        """One Adam update."""
        self.t += 1
        for k, g in grads.items():
            rows = cols if k == "embed" else slice(None)
            m = self.m[k][rows] = 0.9 * self.m[k][rows] + 0.1 * g
            v = self.v[k][rows] = 0.999 * self.v[k][rows] + 0.001 * g * g
            self.p[k][rows] -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)

    def fit(self, word, place, y, epochs, lr=0.002, batch=512, drop=0.0):
        """Mini-batches in random order. The step size shrinks to zero by the end."""
        n = len(y)
        steps, long = epochs * -(-n // batch), (word >= 0).sum(axis=1)
        for _ in range(epochs):
            order = self.rng.permutation(n)
            for i in range(0, n, batch):
                rows = order[i:i + batch]
                w = long[rows].max()  # as wide as the longest title in this batch
                probs, cache = self.forward(word[rows, :w], place[rows, :w], drop)
                self.step(*self.backward(probs, y[rows], cache), lr * (1 - self.t / steps))
        return self

    def probabilities(self, word, place):
        return np.concatenate([self.forward(word[i:i + 4096], place[i:i + 4096])[0] for i in range(0, len(word), 4096)])

    def predict(self, word, place):
        return self.probabilities(word, place).argmax(axis=1)

    def looks(self, word, place):
        """How each word shares out its look: (titles, heads, word that looks, word looked at). Every row adds up to 1."""
        return self.forward(word, place)[1][5][4]  # the shares that attend() keeps for backpropagation
    def size(self):
        return sum(v.size for v in self.p.values())
