import numpy as np
import polars as pl
import pytest
from scipy.sparse import csr_matrix, eye

from attention import TitleNet, attend, softmax
from look import word_orders

WORD = np.array([[0, 1, 2, 1], [3, 0, -1, -1], [4, -1, -1, -1]])  # word 1 appears twice in one title, and two titles are padded
PLACE = np.array([[0, 1, 2, 3], [0, 1, 0, 0], [0, 0, 0, 0]])


def small_net(heads, seed=1):
    parts = csr_matrix(np.array([[1, 0, .5, .5], [0, 1, .5, 0], [0, 0, 1, 0], [1, 0, 0, 1], [0, .3, 0, .7]]))  # words can share parts
    return TitleNet(parts, places=4, classes=3, size=6, heads=heads, hidden=5, seed=seed, dtype=np.float64)


@pytest.mark.parametrize("heads", [0, 1, 2])
def test_backprop_matches_nudging_every_weight(heads):
    """Move each weight up and down a little and measure the loss. Backpropagation has to give the same slope."""
    net, y = small_net(heads), np.array([2, 0, 1])

    def loss():
        return -np.log(net.forward(WORD, PLACE)[0][np.arange(3), y]).mean()

    probs, cache = net.forward(WORD, PLACE)
    grads, cols = net.backward(probs, y, cache)
    assert set(grads) == set(net.p)
    for name, weights in net.p.items():
        measured = np.zeros_like(weights)
        for i in np.ndindex(weights.shape):
            was = weights[i]
            weights[i] = was + 1e-6
            up = loss()
            weights[i] = was - 1e-6
            down = loss()
            weights[i] = was
            measured[i] = (up - down) / 2e-6
        computed = np.zeros_like(weights)
        computed[cols if name == "embed" else slice(None)] = grads[name]
        assert np.abs(measured).max() > 1e-5  # the check means nothing if every slope is zero
        np.testing.assert_allclose(computed, measured, atol=1e-8)


def test_attention_matches_the_formula_done_one_word_at_a_time():
    rng, heads = np.random.default_rng(0), 2
    X, real = rng.normal(size=(3, 4, 6)), WORD >= 0
    p = {name: rng.normal(size=(6, 6)) for name in ("query", "key", "value", "out")}
    Y = attend(X, real, p, heads)[0]
    for t in range(3):
        words = np.flatnonzero(real[t])
        for i in words:
            mix = []
            for part in (slice(0, 3), slice(3, 6)):  # one slice per head
                q, k, v = (X[t] @ p[name][:, part] for name in ("query", "key", "value"))
                look = np.exp([q[i] @ k[j] / np.sqrt(3) for j in words])
                mix.append(sum(share * v[j] for share, j in zip(look / look.sum(), words)))
            np.testing.assert_allclose(Y[t, i], X[t, i] + np.concatenate(mix) @ p["out"])


@pytest.mark.parametrize("heads", [0, 2])
def test_padding_changes_nothing(heads):
    net = small_net(heads)
    together = net.forward(WORD, PLACE)[0]
    for t, n in enumerate((WORD >= 0).sum(axis=1)):
        np.testing.assert_allclose(net.forward(WORD[t:t + 1, :n], PLACE[t:t + 1, :n])[0][0], together[t])


def test_every_word_shares_out_all_of_its_look_and_none_goes_to_padding():
    looks, real = small_net(2).looks(WORD, PLACE), WORD >= 0
    assert looks.shape == (3, 2, 4, 4)
    np.testing.assert_allclose(looks.sum(axis=-1), 1)
    assert (looks * ~real[:, None, None, :]).max() == 0


def test_word_orders_ignores_punctuation_and_rare_titles():
    titles = ["engineer senior", "senior engineer", "senior - engineer", "data analyst", "analyst, data", "analyst data", "lead cook", "cook lead"]
    labels = ["Software", "Other", "Other", "BI", "BI", "BI", "Other", "Other"]
    filings = pl.DataFrame({"title": titles, "label": labels, "times": [2, 1, 1, 2, 1, 1, 2, 1]}).select(pl.col("title", "label").repeat_by("times").explode())
    assert word_orders(filings, enough=2) == [
        [("engineer senior", "Software", 2), ("senior engineer", "Other", 2)],
        [("data analyst", "BI", 2), ("analyst data", "BI", 2)]]  # "cook lead" was filed once, which is too few to count


def test_attention_can_read_word_order_and_an_average_cannot():
    """ "dog bites man" and "man bites dog" have the same words, so an average gives both the same answer."""
    word = np.array([[0, 1, 2], [2, 1, 0]] * 100)
    place, y = np.tile(np.arange(3), (200, 1)), np.array([0, 1] * 100)
    fit = lambda heads, place: TitleNet(eye(3, format="csr"), 3, 2, size=16, heads=heads, hidden=16).fit(word, place, y, epochs=60, lr=0.01, batch=50)  # noqa: E731
    assert (fit(0, place).predict(word, place) == y).mean() == 0.5
    assert (fit(4, place).predict(word, place) == y).mean() == 1.0
    hidden = np.zeros_like(place)  # attention also needs to be told where each word stands
    assert (fit(4, hidden).predict(word, hidden) == y).mean() == 0.5


def test_probabilities_add_up_even_with_huge_scores():
    p = softmax(np.array([[1000.0, 0.0, -np.inf], [1.0, 1.0, 1.0]]))
    assert np.isfinite(p).all() and p[0, 2] == 0
    np.testing.assert_allclose(p.sum(axis=-1), 1)


def test_the_same_seed_gives_the_same_net():
    y = np.array([0, 1, 2])
    a, b, c = (small_net(2, seed=s).fit(WORD, PLACE, y, epochs=5, drop=0.5).p["query"] for s in (3, 3, 4))
    assert (a == b).all() and (a != c).any()
