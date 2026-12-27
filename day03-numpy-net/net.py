"""A small neural net written by hand in numpy: forward pass, backpropagation and Adam.

Inputs are sparse rows, because a job title contains only a few of the many possible words and letter groups.
With hidden=0 there is no hidden layer, and the net is softmax regression, the same kind of model as day 1.
"""
import numpy as np
from scipy.sparse import csr_matrix


def softmax(scores):
    e = np.exp(scores - scores.max(axis=1, keepdims=True))  # subtracting the largest score keeps exp() from overflowing
    return e / e.sum(axis=1, keepdims=True)


class Net:
    def __init__(self, inputs, hidden, classes, seed=0, dtype=np.float32):
        self.rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.first = "W1" if hidden else "W2"  # the layer that reads the sparse input
        if hidden:
            start = {"W1": self.rng.normal(0, 0.1, (inputs, hidden)), "b1": np.zeros(hidden),
                     "W2": self.rng.normal(0, hidden ** -0.5, (hidden, classes)), "b2": np.zeros(classes)}
        else:
            start = {"W2": np.zeros((inputs, classes)), "b2": np.zeros(classes)}
        self.p = {k: v.astype(dtype) for k, v in start.items()}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}  # Adam: running mean of each gradient
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}  # Adam: running mean of its square
        self.t = 0

    def forward(self, X, drop=0.0):
        """Class probabilities, plus what backward() needs."""
        cols, where = np.unique(X.indices, return_inverse=True)  # only touch the inputs that appear in this batch
        small = csr_matrix((X.data, where, X.indptr), shape=(X.shape[0], len(cols)))
        z = small @ self.p[self.first][cols]
        if not self.hidden:
            return softmax(z + self.p["b2"]), (cols, small, None, None)
        z += self.p["b1"]
        on = (z > 0).astype(z.dtype)  # ReLU: a unit passes its value on, or nothing
        if drop:
            on *= (self.rng.random(z.shape) >= drop) / (1 - drop)  # dropout: switch off random units while training
        a = z * on
        return softmax(a @ self.p["W2"] + self.p["b2"]), (cols, small, a, on)

    def backward(self, probs, y, cache):
        """Gradient of the average cross-entropy loss. For the first layer, only the rows in `cols`."""
        cols, small, a, on = cache
        d = probs.copy()
        d[np.arange(len(y)), y] -= 1  # the slope of softmax and cross-entropy together is (guess - truth)
        d /= len(y)
        if not self.hidden:
            return {"W2": small.T @ d, "b2": d.sum(axis=0)}, cols
        back = (d @ self.p["W2"].T) * on  # chain rule: send the error back through the units that were on
        return {"W1": small.T @ back, "b1": back.sum(axis=0), "W2": a.T @ d, "b2": d.sum(axis=0)}, cols

    def step(self, grads, cols, lr):
        """One Adam update."""
        self.t += 1
        for k, g in grads.items():
            rows = cols if k == self.first else slice(None)
            m = self.m[k][rows] = 0.9 * self.m[k][rows] + 0.1 * g
            v = self.v[k][rows] = 0.999 * self.v[k][rows] + 0.001 * g * g
            self.p[k][rows] -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)

    def fit(self, X, y, epochs, lr=0.002, batch=512, drop=0.0, after_epoch=None):
        """Mini-batches in random order. The step size shrinks to zero by the end."""
        n = X.shape[0]
        steps = epochs * -(-n // batch)
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(n)
            for i in range(0, n, batch):
                rows = order[i:i + batch]
                probs, cache = self.forward(X[rows], drop)
                self.step(*self.backward(probs, y[rows], cache), lr * (1 - self.t / steps))
            if after_epoch:
                after_epoch(epoch, self)
        return self

    def predict(self, X):
        return np.concatenate([self.forward(X[i:i + 4096])[0].argmax(axis=1) for i in range(0, X.shape[0], 4096)])

    def size(self):
        return sum(v.size for v in self.p.values())
