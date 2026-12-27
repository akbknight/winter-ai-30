import math
import random

import numpy as np
import pytest
import torch

from counts import Counts
from gpt import GPT, Attention
from jobs import END, Tokenizer, head, line, part_of, split
from match import SharedWords, questions, right
from probe import Copied, halves

TEXT = "Plan the work. Plan the budget. Analyze the data and report the results.\n- Plan 12 visits, then report.\n" * 5


def jobs(n=300):
    return [(f"{11 + i % 40}-{1000 + i // 2}.0{i % 2}", f"Job {i}", "Do things.", [f"Task {i}.", "Attend meetings.", f"Check item {i % 7}."]) for i in range(n)]


def test_tokenizer_gives_the_text_back():
    tok = Tokenizer.learn(TEXT, 140)
    for text in (TEXT, "Completely new words: zebra-crossing @ 9%!", "", "\n\n"):
        assert tok.decode(tok.encode(text)) == text
    assert len(tok.encode("Plan the work.")) < len("Plan the work.") / 2
    assert Tokenizer(list(tok.merges)).encode(TEXT) == tok.encode(TEXT) and len(set(tok.names)) == len(tok.names)


def test_split_keeps_cousins_together_and_test_tasks_new():
    assert part_of("11-1011.00") == part_of("11-1011.03")
    parts = split(jobs())
    codes = {k: {j[0][:7] for j in v} for k, v in parts.items()}
    assert not codes["train"] & codes["test"] and not codes["train"] & codes["check"] and not codes["check"] & codes["test"]
    learned = {t.lower() for j in parts["train"] for t in j[3]}
    assert learned and all(t.lower() not in learned for k in ("check", "test") for j in parts[k] for t in j[3])


def test_counting_by_hand():
    a, b, c = 1, 2, 3
    m = Counts([[a, b, a, b, a, c]], order=2, size=4, off=0.5)
    # Different pieces seen before each one: a after b, b after a, c after a. The first a starts the text and adds nothing new.
    one = {a: (1 - 0.5) / 3 + 0.5 / 4, b: (1 - 0.5) / 3 + 0.5 / 4, c: (1 - 0.5) / 3 + 0.5 / 4, 0: 0.5 / 4}
    # After a: b twice, c once.
    p = m.next([a])
    assert p[b] == pytest.approx((2 - 0.5) / 3 + (0.5 * 2 / 3) * one[b]) and p[0] == pytest.approx((0.5 * 2 / 3) * one[0])


def test_counting_adds_up_to_one():
    dice = random.Random(0)
    texts = [[dice.randrange(12) for _ in range(60)] for _ in range(8)]
    for order in (1, 2, 3, 5):
        m = Counts(texts, order, 15)
        for _ in range(40):
            p = m.next([dice.randrange(15) for _ in range(dice.randrange(7))])
            assert p.sum() == pytest.approx(1) and (p > 0).all()


def test_a_piece_cannot_see_the_ones_after_it():
    torch.manual_seed(0)
    net = GPT(50, room=16, width=32, heads=4, layers=2).eval()
    x = torch.randint(50, (1, 16))
    y = x.clone()
    y[0, 9:] = torch.randint(50, (7,))
    a, b = net(x), net(y)
    assert torch.allclose(a[0, :9], b[0, :9], atol=1e-6) and not torch.allclose(a[0, 9:], b[0, 9:], atol=1e-3)


def test_attention_is_the_formula():
    torch.manual_seed(1)
    look = Attention(12, 3, 8, 0).eval()
    x = torch.randn(1, 5, 12)
    q, k, v = (y[0].view(5, 3, 4).detach() for y in look.ask(x).split(12, 2))
    rows = []
    for t in range(5):
        parts = []
        for h in range(3):
            fit = [float(q[t, h] @ k[s, h]) / 2 for s in range(t + 1)]
            total = sum(map(math.exp, fit))
            parts.append(sum(math.exp(f) / total * v[s, h] for s, f in enumerate(fit)))
        rows.append(torch.cat(parts))
    assert torch.allclose(look(x)[0], look.out(torch.stack(rows)), atol=1e-5)


def test_score_does_not_depend_on_the_batch():
    torch.manual_seed(2)
    net = GPT(30, room=24, width=16, heads=2, layers=2).eval()
    todo = [([1, 2, 3], [4, 5]), ([7], [8, 9, 10, 11, 12]), (list(range(20)), [21, 22, 23])]
    for (logs, hits), (prompt, target) in zip(net.score(todo), todo):
        by_hand = net(torch.tensor([prompt + target]))[0].log_softmax(-1).detach()
        want = [float(by_hand[len(prompt) - 1 + i, t]) for i, t in enumerate(target)]
        assert logs == pytest.approx(want, abs=1e-4) and len(hits) == len(target)


def test_it_can_learn_by_heart():
    torch.manual_seed(3)
    tok = Tokenizer.learn(TEXT, 140)
    ids = torch.tensor([tok.encode(TEXT)[:33]])
    net = GPT(len(tok.names), room=32, width=48, heads=4, layers=2, drop=0)
    push = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(150):
        loss = torch.nn.functional.cross_entropy(net(ids[:, :-1])[0], ids[0, 1:])
        push.zero_grad()
        loss.backward()
        push.step()
    assert loss.item() < 0.05
    start, rest = ids[0, :8].tolist(), ids[0, 8:20].tolist()
    assert net.write([start], stop=0, longest=12, top=1)[0] == rest


def test_shared_words_finds_the_obvious_job():
    three = [("1", "Bakers", "Bake bread and cakes.", ["Mix dough for bread."]), ("2", "Pilots", "Fly planes.", ["Land the plane."]), ("3", "Analysts", "Analyze data.", ["Report data."])]
    grades = SharedWords([j[2] for j in three], 5).grade(three, [("Mix dough for bread.", [0, 1, 2]), ("Analyzing data tables", [2, 0, 1])])
    assert right(grades) == 100 and right([[1, 1, 0]]) == 0


def test_questions_have_one_right_job():
    q = questions(split(jobs())["test"])
    assert all(len(ks) == 10 == len(set(ks)) for _, ks in q) and q == questions(split(jobs())["test"])


def test_longest_copied_run():
    c = Copied(["Mix the dough for bread.", "Bake the bread, then clean the oven."])
    assert c.run("Mix the dough for cakes.") == 4 and c.run("Clean the oven") == 3 and c.run("Fly planes") == 0
    assert c.run("dough for bread. Bake the bread") == 3  # a run cannot cross from one task into the next
    r = c.report(["mix the dough for bread", "Fly big planes far away now"])
    assert r["exact_copy"] == 50 and r["longest_run"] == 2.5 and r["run_of_8_or_more"] == 0 and r["share_in_one_run"] == 50


def test_shuffling_moves_only_the_early_words():
    task = "Plan and run the weekly budget meeting with all the managers."
    h = halves([("1", "Bosses", "Run things.", [task, "Too short to cut."])])
    (a, rest), (b, same), (c, also) = (h[k][0] for k in ("as_written", "shuffled", "gone"))
    assert len(h["as_written"]) == 1 and rest == same == also and a + rest == head("Bosses", "Run things.") + line(task)
    assert a != b and sorted(a.lower().split()) == sorted(b.lower().split()) and a.split()[-1] == b.split()[-1] == c.split()[-1].lower()


def test_layout():
    assert head("Cooks", "Cook food.") + line("Cut meat.") + END == "# Cooks\nCook food.\n- Cut meat.\n<end>"
    assert np.isfinite(Counts([[1, 2]], 3, 5).score([1], [2, 4])[0]).all()
