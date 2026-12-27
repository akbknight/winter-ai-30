import numpy as np
import pytest
from scipy.sparse import csr_matrix

from net import Net, softmax


def loss(net, X, y):
    probs, _ = net.forward(X)
    return -np.log(probs[np.arange(len(y)), y]).mean()


@pytest.mark.parametrize("hidden", [0, 5])
def test_backprop_matches_nudging_every_weight(hidden):
    """Move each weight up and down a little and measure the loss. Backpropagation has to give the same slope."""
    rng = np.random.default_rng(0)
    X = csr_matrix(rng.random((6, 8)) * (rng.random((6, 8)) < 0.5))
    y = rng.integers(0, 3, 6)
    net = Net(8, hidden, 3, seed=1, dtype=np.float64)
    if not hidden:
        net.p["W2"] = rng.normal(size=(8, 3))
    probs, cache = net.forward(X)
    grads, cols = net.backward(probs, y, cache)
    for name, weights in net.p.items():
        measured = np.zeros_like(weights)
        for i in np.ndindex(weights.shape):
            was = weights[i]
            weights[i] = was + 1e-6
            up = loss(net, X, y)
            weights[i] = was - 1e-6
            down = loss(net, X, y)
            weights[i] = was
            measured[i] = (up - down) / 2e-6
        computed = np.zeros_like(weights)
        computed[cols if name == net.first else slice(None)] = grads[name]
        assert np.abs(measured).max() > 1e-3  # the check means nothing if every slope is zero
        np.testing.assert_allclose(computed, measured, atol=1e-8)


def test_a_hidden_layer_learns_xor_and_no_hidden_layer_cannot():
    X = csr_matrix(np.array([[0, 0], [0, 1], [1, 0], [1, 1]] * 50, dtype=float))
    y = np.array([0, 1, 1, 0] * 50)
    flat = Net(2, 0, 2).fit(X, y, epochs=150, lr=0.05, batch=50)
    deep = Net(2, 16, 2).fit(X, y, epochs=150, lr=0.05, batch=50)
    assert (flat.predict(X) == y).mean() <= 0.75
    assert (deep.predict(X) == y).mean() == 1.0


def test_probabilities_add_up_even_with_huge_scores():
    p = softmax(np.array([[1000.0, 0.0, -1000.0], [1.0, 1.0, 1.0]]))
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_allclose(p[1], 1 / 3)


def test_the_same_seed_gives_the_same_net():
    X = csr_matrix(np.eye(6))
    y = np.array([0, 1, 2, 0, 1, 2])
    a, b, c = (Net(6, 4, 3, seed=s).fit(X, y, epochs=5, drop=0.5).p["W1"] for s in (3, 3, 4))
    assert (a == b).all() and (a != c).any()


def test_dropout_is_off_when_predicting():
    X = csr_matrix(np.eye(6))
    net = Net(6, 8, 3)
    first, second = net.forward(X)[0], net.forward(X)[0]
    assert (first == second).all()
    assert (net.forward(X, drop=0.5)[0] != first).any()
