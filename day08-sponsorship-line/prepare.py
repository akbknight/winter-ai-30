"""Keep the U.S. postings, split the employers, and draw the postings that get an answer key.

  python prepare.py [files...]      default: ../data/postings.jsonl.gz and ../data/greenhouse.jsonl.gz
                                    writes ../data/sp-dev.jsonl, ../data/sp-test.jsonl and ../data/sp-counts.json

Only postings the net in rules.py catches can say anything about sponsorship, so the samples come from those:
three in five have a word about sponsorship itself ("sponsor", "visa", "H-1B", "immigration"), and two in five only
a word about the right to work ("authorized", "citizen", "clearance", "E-Verify"). Whole employers go to one side
or the other, so nothing was tuned on an employer that is in the test.
"""
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rules import NET, STRONG, page

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
FILES = [DATA / "postings.jsonl.gz", DATA / "greenhouse.jsonl.gz"]
PER_BOARD = 3  # at most this many postings from one employer in each sample: employers reuse one sentence on every job
SIZES = {"dev": (30, 20), "test": (120, 80)}  # (with a word about sponsorship, with only a word about the right to work)


def load(files: list[Path]) -> list[dict]:
    """U.S. postings with at least 300 characters of text, each job once (Greenhouse lists one job in each city)."""
    seen, out = set(), []
    for f in files:
        if not f.exists():
            continue
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                p = json.loads(line)
                if p.get("us") is not True or len(p.get("text") or "") < 300:
                    continue
                key = (p["system"], p["board"], p["title"].strip().lower(), hashlib.sha1(p["text"].encode()).hexdigest())
                if key not in seen:
                    seen.add(key)
                    out.append(p)
    return out


# The net as it stood when the samples were drawn. "export-controlled" joined rules.NET afterwards, from the building
# set, and the samples were kept as drawn, so the same files still give the same samples.
SAMPLE_NET = re.compile(NET.pattern.replace("export[- ]control", "export control"), re.I)


def group(post: dict) -> str:
    text = page(post)
    return "strong" if STRONG.search(text) else "weak" if SAMPLE_NET.search(text) else "none"


def draw(posts: list[dict], n: int, rng: random.Random) -> list[dict]:
    rng.shuffle(posts)
    per, out = Counter(), []
    for p in posts:
        if per[p["board"]] < PER_BOARD:
            per[p["board"]] += 1
            out.append(p)
            if len(out) == n:
                break
    return out


def main(files: list[Path]) -> None:
    posts = load(files)
    for p in posts:
        p["group"] = group(p)
    boards = sorted({(p["system"], p["board"]) for p in posts})
    random.Random(30).shuffle(boards)
    dev_boards = set(boards[: max(1, len(boards) // 3)])
    sides = defaultdict(lambda: defaultdict(list))
    for p in posts:
        sides["dev" if (p["system"], p["board"]) in dev_boards else "test"][p["group"]].append(p)
    rng = random.Random(30)
    counts = {"postings": len(posts), "boards": len(boards), "by_system": Counter(p["system"] for p in posts),
              "groups": Counter(p["group"] for p in posts)}
    for name, (strong, weak) in SIZES.items():
        keep = draw(sides[name]["strong"], strong, rng) + draw(sides[name]["weak"], weak, rng)
        rng.shuffle(keep)
        with open(DATA / f"sp-{name}.jsonl", "w", encoding="utf-8") as f:
            for p in keep:
                f.write(json.dumps({k: p[k] for k in ("system", "board", "id", "title", "location", "text", "group")}, ensure_ascii=False) + "\n")
        if not keep:
            print(f"Note: the {name} set is empty. With very few boards, all the postings that mention the right to work can land on one side: fetch more boards, or try the other set.", file=sys.stderr)
        counts[name] = {"postings": len(keep), "boards": len({p["board"] for p in keep}), "groups": Counter(p["group"] for p in keep),
                        "pool": {g: len(v) for g, v in sides[name].items()}}
    (DATA / "sp-counts.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main([Path(x) for x in sys.argv[1:]] or FILES)
