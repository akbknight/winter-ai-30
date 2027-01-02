"""Which skills show up together in job postings, and do a posting's other skills predict the one it's missing?

  python skills.py --db path/to/jobs.sqlite                               # the job scanner's database, not in this repo
  python skills.py --jsonl examples/postings.jsonl --out example-results.json

It writes counts and shares only: no posting text and no employer names.
"""
import argparse
import hashlib
import html
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
BEFORE, AFTER = r"(?<![A-Za-z0-9+#])", r"(?![A-Za-z0-9+#])"
METHODS = ["Most common skills", "Skills seen together", "Most similar postings"]


def pct(share: float) -> int:
    """A share as a whole percent, halves rounded up (0.645 is 65)."""
    return int(100 * share + 0.5 + 1e-9)


def load_skills(path=HERE / "skills.json"):
    """One regex per skill, whole words only."""
    out = []
    for s in json.loads(Path(path).read_text(encoding="utf-8"))["skills"]:
        if "regex" in s:
            rx = s["regex"]
        else:
            parts = [r"(?i:%s)" % re.escape(p) for p in s.get("ci", [])] + [re.escape(p) for p in s.get("cs", [])]
            rx = BEFORE + "(?:" + "|".join(parts) + ")" + AFTER
        if s.get("not_next"):
            rx += r"(?!\s+(?i:%s)\b)" % "|".join(map(re.escape, s["not_next"]))
        out.append((s["name"], s["kind"], re.compile(rx)))
    return out


SKILLS = load_skills()
NAMES = [n for n, _, _ in SKILLS]
KIND = {n: k for n, k, _ in SKILLS}


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or "")))


def skills_in(text: str, employer: str = "") -> set[str]:
    """The skills a text asks for. A skill named in the employer's own name (Salesforce at Salesforce) doesn't count."""
    t, boss = clean(text), employer.lower()
    return {name for name, _, rx in SKILLS if rx.search(t) and name.lower() not in boss}


def from_db(path):
    con = sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro", uri=True)
    for employer, title, us, description, seen in con.execute("select employer, title, us, description, first_seen from jobs"):
        yield {"employer": employer or "", "title": title or "", "us": us, "description": description or "", "first_seen": seen or ""}


def from_jsonl(path):
    with open(path, encoding="utf-8") as f:
        yield from (json.loads(x) for x in f if x.strip())


def prepare(rows, min_length=0):
    """U.S. postings with a full description, once each (many employers post one job in several places), with their skills."""
    seen, posts, counts = set(), [], Counter()
    for r in rows:
        counts["rows"] += 1
        if r.get("us") != 1 or len(r.get("description") or "") < min_length:
            continue
        counts["us_with_text"] += 1
        key = hashlib.sha1("|".join([r["employer"].lower(), r["title"].lower().strip(), clean(r["description"])[:3000]]).encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        posts.append({"employer": r["employer"], "analyst": "analyst" in r["title"].lower(), "seen": r.get("first_seen", ""),
                      "skills": skills_in(r["title"] + ". " + r["description"], r["employer"])})
    counts["unique"] = len(posts)
    counts["with_a_skill"] = sum(bool(p["skills"]) for p in posts)
    counts["analyst_titles"] = sum(p["analyst"] for p in posts)
    counts["employers"] = len({p["employer"].lower() for p in posts})
    return posts, dict(counts)


def matrix(posts, names=NAMES):
    idx = {n: i for i, n in enumerate(names)}
    X = np.zeros((len(posts), len(names)), dtype=np.float32)
    for r, p in enumerate(posts):
        for s in p["skills"]:
            X[r, idx[s]] = 1
    return X


def together(X, names=NAMES, top=12, min_count=30):
    """How often each skill shows up, and how often one comes with another."""
    n, count, C = X.shape[0], X.sum(0), X.T @ X
    order = [int(i) for i in np.argsort(-count, kind="stable") if count[i] > 0]
    share = lambda a, b: round(float(C[a, b] / C[a, a]), 4)
    top_i = order[:top]
    pairs = []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if min(count[a], count[b], C[a, b]) >= min_count:
                pairs.append({"pair": [names[a], names[b]], "together": int(C[a, b]), "lift": round(float(C[a, b] * n / (count[a] * count[b])), 1)})
    pairs.sort(key=lambda p: -p["lift"])
    return {"postings": n,
            "skills": [{"name": names[i], "kind": KIND.get(names[i], ""), "postings": int(count[i]), "share": round(float(count[i] / n), 4)} for i in order],
            "heatmap": {"skills": [names[i] for i in top_i], "share": [[share(a, b) if a != b else None for b in top_i] for a in top_i]},
            "also_ask": {names[a]: [[names[b], share(a, b)] for b in np.argsort(-C[a], kind="stable") if b != a and C[a, b] > 0][:5] for a in top_i},
            "pairs_by_lift": pairs[:15]}


def scores(method, E, Xtr, freq, P, k=100):
    """A score for every skill, for each row of E (the skills a posting shows). The ones it shows can't be guessed."""
    if method == "Most common skills":
        S = np.tile(freq, (E.shape[0], 1))
    elif method == "Skills seen together":
        S = E @ P + 1e-6 * freq
    else:
        inter = E @ Xtr.T
        sims = inter / (E.sum(1, keepdims=True) + Xtr.sum(1)[None, :] - inter)
        near = np.argpartition(-sims, min(k, Xtr.shape[0] - 1), axis=1)[:, :k]
        S = Xtr[near].sum(1) + 1e-6 * freq
    S = np.array(S, dtype=np.float64)
    S[E > 0] = -np.inf
    return S


def rank_of(S, hidden):
    """Where the hidden skill lands in each row's ranking: 0 means first guess."""
    return np.argmax(np.argsort(-S, axis=1, kind="stable") == hidden[:, None], axis=1)


def in_test(employer: str) -> bool:
    """One employer in five goes to the test, the same ones every run, so no employer's postings are on both sides."""
    return int(hashlib.sha1(employer.lower().encode()).hexdigest(), 16) % 5 == 0


def test(posts, names=NAMES):
    """Hide each skill of each test posting in turn and guess it from the others."""
    train = [p for p in posts if not in_test(p["employer"])]
    held = [p for p in posts if in_test(p["employer"]) and len(p["skills"]) >= 2]
    Xtr, Xte = matrix(train, names), matrix(held, names)
    freq = Xtr.mean(0)
    C = Xtr.T @ Xtr
    P = C / np.maximum(np.diag(C), 1)[:, None]
    np.fill_diagonal(P, 0)
    E, H = [], []
    for row in Xte:
        for h in np.flatnonzero(row):
            e = row.copy()
            e[h] = 0
            E.append(e)
            H.append(h)
    out = {"train_postings": len(train), "test_postings": len(held), "test_employers": len({p["employer"].lower() for p in held}),
           "cases": len(H), "methods": {}}
    if not H:
        return out
    E, H = np.array(E), np.array(H)
    for m in METHODS:
        ranks = np.concatenate([rank_of(scores(m, E[i:i + 500], Xtr, freq, P), H[i:i + 500]) for i in range(0, len(H), 500)])
        out["methods"][m] = {"first_guess": round(float((ranks < 1).mean()), 4), "top_3": round(float((ranks < 3).mean()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--db")
    src.add_argument("--jsonl")
    ap.add_argument("--out", default=str(HERE / "results.json"))
    a = ap.parse_args()
    posts, counts = prepare(from_db(a.db), 500) if a.db else prepare(from_jsonl(a.jsonl))
    seen = sorted(p["seen"][:10] for p in posts if p["seen"])
    res = {"seen_between": [seen[0], seen[-1]] if seen else None, "counts": counts, "skill_list": len(NAMES),
           "together": together(matrix(posts)), "test": test(posts)}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    t = res["together"]
    print(f"{counts['unique']} unique U.S. postings from {counts['employers']} employers, {counts['with_a_skill']} ask for at least one of {len(NAMES)} skills")
    print("most asked for:", ", ".join(f"{s['name']} {pct(s['share'])}%" for s in t["skills"][:12]))
    for k, v in list(t["also_ask"].items())[:6]:
        print(f"  with {k}:", ", ".join(f"{b} {pct(s)}%" for b, s in v[:3]))
    print("pairs by lift:", ", ".join(f"{'+'.join(p['pair'])} {p['lift']}" for p in t["pairs_by_lift"][:6]))
    tt = res["test"]
    print(f"test: {tt['test_postings']} postings from {tt['test_employers']} employers never seen in training, {tt['cases']} hidden skills")
    for m, v in tt["methods"].items():
        print(f"  {m:24} first guess {100 * v['first_guess']:.1f}%   top 3 {100 * v['top_3']:.1f}%")


if __name__ == "__main__":
    main()
