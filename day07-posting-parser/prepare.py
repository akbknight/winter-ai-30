"""Split the postings into a set to build on and a set to test on, keeping the ones whose answer is known.

  python prepare.py [--quick]       reads ../data/postings.jsonl.gz, writes ../data/dev.jsonl, ../data/test.jsonl and ../data/counts.json

A posting counts for pay when its employer entered a base pay in US dollars, by the year or the hour, and both numbers
appear somewhere in its text. It counts for workplace when the employer chose remote, hybrid or on-site. Whole boards go
to one side or the other, so the rules were never tuned on an employer that is in the test.
"""
import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
PER_BOARD = 8  # at most this many postings from one employer in each set, so one company's template can't decide the score
SIZES = {"dev": 60, "test": 200}  # postings per question that every method reads
NUMBER = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?\s?([kK](?![a-zA-Z]))?")


def amounts(text: str) -> set[float]:
    """Every number in the text, with 120K read as 120000."""
    out = set()
    for m in NUMBER.finditer(text):
        v = float(m.group(1).replace(",", "") + ("." + m.group(2) if m.group(2) else ""))
        out.add(round(v * (1000 if m.group(3) else 1), 2))
    return out


def stated(post: dict) -> bool:
    """Does the text show both ends of the pay the employer entered? This only checks; it never picks a range."""
    seen = amounts(post["text"])
    return round(float(post["pay"]["min"]), 2) in seen and round(float(post["pay"]["max"]), 2) in seen


def side(board: str) -> str:
    return "dev" if int(hashlib.sha1(board.encode()).hexdigest()[:8], 16) % 3 == 0 else "test"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="10 postings per question, for a check that everything runs")
    quick = ap.parse_args().quick
    with gzip.open(DATA / "postings.jsonl.gz", "rt", encoding="utf-8") as f:
        posts = [json.loads(line) for line in f]
    seen, unique = set(), []
    for p in posts:
        if (p["system"], p["id"]) not in seen:
            seen.add((p["system"], p["id"]))
            unique.append(p)
    us = [p for p in unique if p["us"] and len(p["text"]) >= 300]
    paid = [p for p in us if p["pay"] and p["pay"]["currency"] == "USD" and p["pay"]["period"] in ("year", "hour") and p["pay"]["min"] > 0 and p["pay"]["max"] >= p["pay"]["min"]]
    shown = [p for p in paid if stated(p)]
    placed = [p for p in us if p["workplace"]]
    counts = {"postings": len(unique), "boards": len({(p["system"], p["board"]) for p in unique}), "us_postings": len(us),
              "us_with_usd_pay": len(paid), "pay_in_text": len(shown), "dollar_sign_but_other_numbers": sum("$" in p["text"] for p in paid if not stated(p)),
              "us_with_workplace": len(placed), "workplace_mix": dict(Counter(p["workplace"] for p in placed))}
    rng = random.Random(0)
    out = {}
    for name in ("dev", "test"):
        picked = {}
        for question, pool in (("pay", shown), ("workplace", placed)):
            by_board = defaultdict(list)
            for p in pool:
                if side(p["board"]) == name:
                    by_board[(p["system"], p["board"])].append(p)
            capped = []
            for key in sorted(by_board):
                group = by_board[key][:]
                rng.shuffle(group)
                capped += group[:PER_BOARD]
            rng.shuffle(capped)
            size = 10 if quick else SIZES[name]
            counts[f"{name}_{question}_pool"] = len(capped)
            for p in capped[:size]:
                picked.setdefault((p["system"], p["id"]), {**p, "for_pay": False, "for_workplace": False})[f"for_{question}"] = True
        out[name] = list(picked.values())
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for p in out[name]:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        counts[f"{name}_postings"] = len(out[name])
        counts[f"{name}_boards"] = len({(p["system"], p["board"]) for p in out[name]})
    (DATA / "counts.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
