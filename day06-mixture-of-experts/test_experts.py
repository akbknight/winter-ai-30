import math

import numpy as np
import polars as pl
import pytest
import torch

from experts import Experts, Net
from filings import LONGEST, LOW, PARTS, ROOM, STEP, STEPS, Lookup, Pieces, money, split, step_of
from look import favorites, name_it, send_home, shares, watch
from train import batches, grade, summary
from words import DEVICE, Words, bags, fit, marks, middle

ROWS = pl.DataFrame({
    "date": ["2026-04-02", "2026-05-01", "2026-05-09", "2026-06-20", "2026-06-23", "2026-06-30"],
    "title": ["data analyst", "data analyst", "data analyst", "nurse", "data analyst", "pilot"],
    "employer": ["acme llc", "acme llc", "zeta inc", "city hospital", "new shop", "air co"],
    "city": ["dallas, tx", "dallas, tx", "austin, tx", "dallas, tx", "austin, tx", "reno, nv"],
    "occupation": ["data scientists", "data scientists", "statisticians", "registered nurses", "data scientists", "airline pilots"],
    "pay": [80_000.0, 90_000.0, 100_000.0, 70_000.0, 95_000.0, 150_000.0]})


def mixture(width=12, hidden=8, count=5, pick=2, seed=0, ids=None, **more):
    torch.manual_seed(seed)
    m = Experts(width, hidden, count, pick, **more)
    ids = ids if ids is not None else torch.randint(1, 30, (3, 7))
    m.real = (ids.flatten() >= 0).nonzero()[:, 0]
    m.ids = ids.flatten()[m.real]
    return m, torch.randn(*ids.shape, width)


def test_mixture_is_the_formula():
    m, x = mixture()
    got = m.eval()(x)
    for b in range(3):
        for t in range(7):
            grades = (m.router.weight @ x[b, t]).tolist()
            top = sorted(range(5), key=lambda i: -grades[i])[:2]
            total = sum(math.exp(grades[i]) for i in top)
            want = sum(math.exp(grades[i]) / total * m.alone(i, x[b, t])[0] for i in top)
            assert torch.allclose(got[b, t], want, atol=1e-5)


def test_only_the_picked_experts_work_and_nobody_works_on_padding():
    ids = torch.randint(1, 30, (4, 9))
    ids[1, 5:] = ids[3, 2:] = -1
    m, x = mixture(ids=ids)
    out, pieces = m(x), int((ids >= 0).sum())
    assert m.load.tolist() == m.who.flatten().bincount(minlength=5).tolist() and int(m.load.sum()) == 2 * pieces
    assert (out[ids < 0] == 0).all() and (out[ids >= 0] != 0).any(-1).all()
    x[ids < 0] = 1e6  # whatever stands in the padding, the rest stays the same
    assert torch.equal(m(x)[ids >= 0], out[ids >= 0])


def test_one_expert_is_a_plain_net():
    m, x = mixture(count=1, pick=1)
    assert torch.allclose(m(x), m.alone(0, x), atol=1e-6)


def test_an_expert_sent_home_gets_nothing():
    m, x = mixture()
    m.eval()(x)
    busiest = int(m.who.flatten().bincount().argmax())
    m.away = [busiest]
    m(x)
    assert busiest not in m.who


def test_uneven_is_one_when_the_work_is_shared_and_high_when_it_is_not():
    m, x = mixture(count=8, ids=torch.ones(1, 4000, dtype=torch.long))
    m.train()(x)
    assert 1 <= float(m.uneven.detach()) < 1.2
    with torch.no_grad():
        m.router.weight.zero_()
        m.router.weight[:2, 0] = 200.0
    m(x.abs())
    assert float(m.uneven.detach()) == pytest.approx(4, abs=0.05)  # 8 experts, and the same 2 do everything


def test_a_random_chart_always_sends_a_piece_to_the_same_experts():
    chart = torch.stack([torch.randperm(5)[:2] for _ in range(30)])
    m, x = mixture(chart=chart)
    m(x)
    assert torch.equal(m.who, chart[m.ids]) and not hasattr(m, "router")


def test_weights():
    nets = {k: Net(500, k, ROOM, width=32, heads=2, layers=2).weights() for k in ("small", "experts", "random", "big")}
    assert nets["small"][0] == nets["small"][1] and nets["big"][0] == nets["big"][1]
    routers = 2 * 32 * 8
    bias = lambda nets_, hidden: 2 * nets_ * (hidden + 32)  # noqa: E731
    assert nets["experts"][0] - routers - bias(8, 64) == nets["big"][0] - bias(1, 512)  # the same multiplications in all
    assert nets["experts"][1] - routers - bias(2, 64) == nets["small"][0] - bias(1, 128)  # and per piece
    assert nets["random"][0] == nets["experts"][0] - routers


@pytest.mark.parametrize("kind", ["experts", "random"])
def test_a_piece_cannot_see_the_ones_after_it(kind):
    torch.manual_seed(1)
    net = Net(50, kind, 16, width=32, heads=4, layers=2).eval()
    x = torch.randint(1, 50, (1, 16))
    y = x.clone()
    y[0, 9:] = torch.randint(1, 50, (7,))
    a, b = net(x), net(y)
    assert torch.allclose(a[0, :9], b[0, :9], atol=1e-5) and not torch.allclose(a[0, 9:], b[0, 9:], atol=1e-3)


def test_padding_changes_nothing():
    torch.manual_seed(2)
    net = Net(50, "experts", 16, width=32, heads=4, layers=2).eval()
    x = torch.randint(1, 50, (1, 6))
    long = torch.cat([x, torch.full((1, 5), -1)], 1)
    assert torch.allclose(net(x)[0], net(long)[0, :6], atol=1e-5)


def test_filings_become_pieces_and_back():
    pieces = Pieces.learn(ROWS, 140)
    ids, part = pieces.encode(ROWS)
    assert ids.shape == (6, ROOM + 1) and (ids[:, 0] == 0).all()
    for i, row in enumerate(ROWS.iter_rows(named=True)):
        for n, name in enumerate(LONGEST):
            where = np.flatnonzero(part[i] == n) + 1
            assert ids[i, where[-1]] == pieces.bar and pieces.tok.decode(ids[i, where[:-1]]) == row[name]
        pay = np.flatnonzero(part[i] == PARTS.index("pay")) + 1
        assert len(pay) == 1 and abs(money(ids[i, pay[0]] - pieces.pay) / row["pay"] - 1) < 0.025
        assert (ids[i, pay[0] + 1:] == -1).all() and (part[i, pay[0]:] == -1).all()


def test_pay_steps():
    assert step_of([LOW, 1, 10**9]).tolist() == [0, 0, STEPS - 1] and money(1) == pytest.approx(LOW * STEP)
    pay = np.geomspace(LOW, float(money(STEPS - 1)), 500)
    assert (np.abs(money(step_of(pay)) / pay - 1) < 0.026).all()


def test_split_by_date():
    parts = split(ROWS, ROWS.head(2))
    assert parts["train"].height == 4 and parts["check"].height == 2 and parts["train"]["date"].max() < parts["check"]["date"].min()


def test_lookup_tries_the_closest_match_first():
    table = Lookup(ROWS.head(4), 1)
    ask = pl.DataFrame({"title": ["data analyst"] * 3 + ["cook"], "employer": ["acme llc", "zeta inc", "nobody", "nobody"], "city": ["dallas, tx", "dallas, tx", "austin, tx", "reno, nv"],
                        "occupation": ["data scientists"] * 3 + ["cooks"]})
    assert table.guess(ask, "occupation").to_list() == ["data scientists", "statisticians", "data scientists", "data scientists"]
    assert table.guess(ask, "pay").to_list() == [85_000, 100_000, 100_000, 85_000]  # same job, same employer, same title and city, everyone


def test_grade_matches_working_it_out_by_hand():
    torch.manual_seed(3)
    pieces = Pieces.learn(ROWS, 140)
    ids, part = (torch.tensor(a) for a in pieces.encode(ROWS))
    net = Net(pieces.size, "experts", ROOM, width=16, heads=2, layers=1).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bits, named, guess = grade(net.to(device), ids.to(device), part.to(device), pieces.pay, rows=4)
    net.to("cpu")
    for i in range(6):
        n = int((part[i] >= 0).sum())
        chance = net(ids[i:i + 1, :n])[0].softmax(-1).detach()
        surprise = [-math.log2(chance[t, ids[i, t + 1]]) for t in range(n)]
        for k in range(len(PARTS)):
            assert bits[i, k] == pytest.approx(sum(s for t, s in enumerate(surprise) if part[i, t] == k), abs=0.02)
        assert named[i] == all(chance[t].argmax() == ids[i, t + 1] for t in range(n) if part[i, t] == 3)
        pay = chance[n - 1, pieces.pay:] / chance[n - 1, pieces.pay:].sum()
        assert guess[i] == int((pay.cumsum(0) < 0.5).sum())
    s = summary(ROWS, bits, named, step_of(ROWS["pay"]), np.array([False] * 4 + [True] * 2))
    assert s["pay_miss"] < 2.6 and s["bits"] == pytest.approx(sum(s["bits_by_part"].values()), abs=0.01)


def test_batches_use_every_filing_once_per_round():
    ids = torch.arange(10).repeat_interleave(3).view(10, 3)
    part = torch.zeros(10, 2, dtype=torch.long)
    feed = batches(ids, part, 4, 0)
    assert sorted(torch.cat([next(feed)[:, 0] for _ in range(3)]).tolist()) == list(range(10))


def test_it_can_learn_by_heart():
    torch.manual_seed(4)
    pieces = Pieces.learn(ROWS, 140)
    x = torch.tensor(pieces.encode(ROWS)[0])
    net = Net(pieces.size, "experts", ROOM, width=48, heads=4, layers=2, drop=0)
    push = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(200):
        loss = torch.nn.functional.cross_entropy(net(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), ignore_index=-1) + 0.01 * sum(m.uneven for m in net.mixtures)
        push.zero_grad()
        loss.backward()
        push.step()
    assert loss.item() < 0.35  # the first piece of each filing can't be known in advance


def test_every_expert_learns():
    m, x = mixture(ids=torch.randint(1, 30, (20, 7)))
    m(x).square().sum().backward()
    assert (m.weight1.grad.flatten(1).abs().sum(1) > 0).all() and m.router.weight.grad.abs().sum() > 0


def test_watch_lines_up_with_the_pieces():
    torch.manual_seed(5)
    net = Net(30, "random", 8, width=16, heads=2, layers=2).eval()  # its chart says who should have worked on each piece
    ids = torch.randint(1, 30, (5, 9))
    ids[1, 4:] = ids[3, 7:] = -1
    part = torch.where(ids[:, 1:] >= 0, 0, -1)
    who = watch(net, ids, part, rows=2)
    x = ids[:, :-1][part >= 0]
    assert who.shape == (2, len(x), 2) and all((who[layer] == m.chart[x].numpy()).all() for layer, m in enumerate(net.mixtures))


def test_shares_and_naming_the_expert():
    who, part = np.array([[0, 1], [0, 2], [3, 1], [3, 1]]), np.array([0, 0, 1, 1])
    table = shares(who, part, 4)
    assert table[0].tolist() == [0.5, 0.25, 0.25, 0] and table[1].tolist() == [0, 0.5, 0, 0.5]
    first, clue, learn = np.array([0, 0, 3, 0, 3, 0]), np.array([5, 5, 6, 5, 6, 7]), np.array([True, True, True, False, False, False])
    assert name_it(first, clue, learn) == 1.0  # 7 never came up, so it falls back on the most common expert
    assert name_it(first, np.zeros(6, int), learn) == pytest.approx(2 / 3)


def test_favorites_are_the_pieces_an_expert_gets_most():
    piece = np.repeat([4, 5, 6], [10, 10, 3])
    who = np.array([[0, 1]] * 9 + [[2, 1]] + [[2, 0]] * 10 + [[0, 1]] * 3)
    best = favorites(who, piece, str, 3, least=5, top=1)
    assert best == [[["5", 100]], [["4", 100]], [["5", 100]]]


def test_sending_everyone_home_once_leaves_the_net_as_it_was():
    torch.manual_seed(6)
    pieces = Pieces.learn(ROWS, 140)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids, part = (torch.tensor(a, device=device) for a in pieces.encode(ROWS))
    net = Net(pieces.size, "experts", ROOM, width=16, heads=2, layers=2).to(device).eval()
    before = net(ids[:, :-1])
    everyone, lost = send_home(net, ids, part, pieces.pay)
    assert lost.shape == (2, 8, len(PARTS)) and np.abs(lost).max() > 0 and len(everyone) == len(PARTS)
    assert all(m.away == [] for m in net.mixtures) and torch.equal(net(ids[:, :-1]), before)


def test_marks():
    got = marks("senior data analyst", "acme, inc.", "dallas, tx", "statisticians")
    assert got == ["title senior", "title data", "title analyst", "title senior data", "title data analyst", "employer acme", "employer inc",
                   "title = senior data analyst", "employer = acme, inc.", "city = dallas, tx", "state = tx", "occupation = statisticians"]
    assert marks("nurse nurse", "x", "y, tx")[:2] == ["title nurse", "title nurse nurse"]  # each mark counts once


def test_word_model_is_a_sum_of_weights():
    number = {"title data": 1, "title analyst": 2, "state = tx": 3}
    x = bags(ROWS.head(4), number, False).cpu()
    assert sorted(x[0].tolist()) == [1, 2, 3] and sorted(x[3].tolist()) == [0, 0, 3]  # a nurse in Texas: only the state is known
    model = Words(3, 2)
    model.weight.weight.data = torch.tensor([[9.0, 9.0], [1, 0], [0, 2], [5, 5]])
    model.usual.data = torch.tensor([0.5, 0.0])
    assert model(x)[0].tolist() == [6.5, 7.0] and model(x)[3].tolist() == [5.5, 5.0]


def test_word_model_learns_and_keeps_its_best_round():
    x, y = torch.tensor([[1, 0], [2, 0], [1, 3], [2, 3]] * 50, device=DEVICE), torch.tensor([0, 1, 0, 1] * 50, device=DEVICE)
    seen = []

    def grade(model):
        seen.append(float((model(x).argmax(-1) == y).float().mean()))
        return -len(seen)  # pretend every round is worse than the one before

    model, score, round_ = fit(x, y, 2, 3, grade, 0.05, rows=20)
    assert seen[0] == 1.0 and round_ == 1 and score == -1 and len(seen) == 3  # it stops after two worse rounds


def test_middle_of_the_pay_steps():
    score = torch.log(torch.tensor([[0.2, 0.2, 0.2, 0.4], [0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]]))
    assert middle(score).tolist() == [2, 0, 3]
