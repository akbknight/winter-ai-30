"""Print what the person writing the answer key reads: each sampled posting's title and the sentences the net caught.

  python sheet.py --set test > sheet.txt

No method's answer is shown. Sentences about sponsorship come first, then the ones about citizenship, clearance or
export rules, then the rest (equal opportunity lines and the like), at most 8 per posting.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from rules import STRONG, page, passages

DATA = Path(__file__).resolve().parent.parent / "data"
SHARP = re.compile(r"citizen|clearance|u\.?s\.? persons?\b|itar\b|export[- ]control|green card|permanent resident", re.I)
EEO = re.compile(r"regardless|without regard|on the basis|discriminat|protected|equal (employment )?opportunity", re.I)


def order(found: list[str]) -> list[str]:
    rank = lambda s: 0 if STRONG.search(s) else 1 if SHARP.search(s) and not EEO.search(s) else 2
    return sorted(found, key=rank)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test", choices=["dev", "test"])
    a = ap.parse_args()
    if not (DATA / f"sp-{a.set}.jsonl").read_text(encoding="utf-8").strip():
        sys.exit(f"No postings in the {a.set} set. With very few boards, all the postings that mention the right to work can land on one side: fetch more boards, or try the other set.")
    for i, line in enumerate(open(DATA / f"sp-{a.set}.jsonl", encoding="utf-8"), 1):
        p = json.loads(line)
        print(f"[{i}] {p['system']}:{p['id']} | {p['title'][:70]}")
        found = order(passages(page(p)))
        for s in found[:8]:
            print("  - " + (s if len(s) <= 320 else s[:320] + " ..."))
        if len(found) > 8:
            print(f"  (+{len(found) - 8} more)")


if __name__ == "__main__":
    main()
