"""Score the phrase list and the local models against the answer key, on employers nothing was tuned on.

  python evaluate.py [--set test] [--models nemotron-3-nano:4b,qwen3:4b-instruct-2507-q4_K_M]

The answer key is ../data/sp-labels.json: {"dev": {key: answer}, "test": {key: answer}}, one answer per posting,
written by reading the posting's own sentences before any method's answer was looked at. Model answers are kept in
../data/sp-answers.jsonl, so a second run only asks for what is missing.
"""
import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

import model
import rules

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
ANSWERS = ("no", "yes", "not said")
TOO_HOT, COOL_AGAIN = 87, 80  # the card's own target is 87 C; the laptop runs with its lid closed


def key(post: dict) -> str:
    return f"{post['system']}:{post['id']}"


def heat() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=15).stdout
        return round(float(out.strip().splitlines()[0]))  # some drivers print 86.09
    except Exception:
        return 0


def setup(models: list[str]) -> dict:
    """What the numbers were measured on: the graphics card, Ollama's version and each model's size."""
    out = {"card": None, "ollama": None, "models": {}}
    try:
        out["card"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=15).stdout.strip().splitlines()[0]
    except Exception:
        pass
    base = model.URL.rsplit("/api/", 1)[0]
    try:
        out["ollama"] = httpx.get(base + "/api/version", timeout=30).json().get("version")
        for name in models:
            d = httpx.post(base + "/api/show", json={"model": name}, timeout=60).json()["details"]
            out["models"][name] = {"parameters": d.get("parameter_size"), "quantization": d.get("quantization_level")}
    except (httpx.HTTPError, KeyError, ValueError):
        pass
    return out


def answers_for(name: str, posts: list[dict], cache: dict) -> tuple[dict, list[float]]:
    todo = [p for p in posts if (name, model.PROMPT, key(p)) not in cache]
    with httpx.Client() as client:
        for i, p in enumerate(todo):
            if i % 10 == 0 and heat() >= TOO_HOT:
                print(f"  card at {heat()} C, resting", flush=True)
                t = time.time()
                while heat() > COOL_AGAIN and time.time() - t < 180:  # at most 3 minutes, in case something else keeps the card warm
                    time.sleep(15)
            start = time.perf_counter()
            try:
                a = model.ask(client, name, p)
            except (httpx.HTTPError, KeyError, ValueError) as e:
                a = {"stance": "not said", "quote": "", "error": str(e)[:200]}
            took = time.perf_counter() - start
            cache[(name, model.PROMPT, key(p))] = {"answer": a, "seconds": took}
            with open(DATA / "sp-answers.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"model": name, "prompt": model.PROMPT, "key": key(p), "answer": a, "seconds": round(took, 3)}, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {name}: {i + 1} of {len(todo)}", flush=True)
        if todo:
            httpx.post(model.URL.replace("/chat", "/generate"), json={"model": name, "keep_alive": 0}, timeout=60)  # frees the card
    got = {key(p): cache[(name, model.PROMPT, key(p))]["answer"]["stance"] for p in posts}
    return got, [cache[(name, model.PROMPT, key(p))]["seconds"] for p in posts]


def score(posts: list[dict], truth: dict, guess: dict) -> dict:
    out = {"n": len(posts), "right": sum(guess[key(p)] == truth[key(p)] for p in posts)}
    out["share"] = round(out["right"] / max(len(posts), 1), 4)
    for a in ("no", "yes"):
        said = [p for p in posts if guess[key(p)] == a]
        real = [p for p in posts if truth[key(p)] == a]
        hit = sum(truth[key(p)] == a for p in said)
        out[a] = {"said": len(said), "real": len(real), "right": hit,
                  "precision": round(hit / len(said), 4) if said else None, "recall": round(hit / len(real), 4) if real else None}
    out["by_group"] = {g: round(sum(guess[key(p)] == truth[key(p)] for p in ps) / len(ps), 4)
                       for g in ("strong", "weak") if (ps := [p for p in posts if p["group"] == g])}
    out["confusion"] = dict(Counter(f"{truth[key(p)]} -> {guess[key(p)]}" for p in posts if guess[key(p)] != truth[key(p)]))
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test", choices=["dev", "test"])
    ap.add_argument("--models", default="nemotron-3-nano:4b,qwen3:4b-instruct-2507-q4_K_M")
    a = ap.parse_args()
    posts = [json.loads(line) for line in open(DATA / f"sp-{a.set}.jsonl", encoding="utf-8")]
    if not (DATA / "sp-labels.json").exists():
        sys.exit("No answer key yet: read `python sheet.py --set dev` and write ../data/sp-labels.json "
                 'as {"dev": {"<system>:<id>": "no" | "yes" | "not said"}}')
    truth = json.loads((DATA / "sp-labels.json").read_text(encoding="utf-8")).get(a.set, {})
    posts = [p for p in posts if key(p) in truth]
    if not posts:
        sys.exit(f"No labeled postings in the {a.set} set. With very few boards, all the postings that mention the right to work can land on one side: fetch more boards, or try the other set.")
    assert all(truth[key(p)] in ANSWERS for p in posts), "every answer is no, yes or not said"
    cache = {}
    if (DATA / "sp-answers.jsonl").exists():
        for line in open(DATA / "sp-answers.jsonl", encoding="utf-8"):
            r = json.loads(line)
            cache[(r["model"], r.get("prompt"), r["key"])] = {"answer": r["answer"], "seconds": r["seconds"]}
    start = time.perf_counter()
    by_rules = {key(p): rules.stance(p)[0] for p in posts}
    timing = {"rules": round((time.perf_counter() - start) / max(len(posts), 1), 5)}
    methods = {"rules": by_rules}
    for name in [m for m in a.models.split(",") if m]:
        got, seconds = answers_for(name, posts, cache)
        methods[name] = got
        timing[name] = round(sorted(seconds)[len(seconds) // 2], 3)  # the saved answers keep 3 decimals
        methods[f"rules, then {name}"] = {k: by_rules[k] if by_rules[k] != "not said" else got[k] for k in got}
    most = Counter(truth[key(p)] for p in posts).most_common(1)[0][0]
    methods[f'always "{most}"'] = {key(p): most for p in posts}
    report = {name: score(posts, truth, g) for name, g in methods.items()}
    counts = json.loads((DATA / "sp-counts.json").read_text(encoding="utf-8"))
    result = {"set": a.set, "answer_key": dict(Counter(truth[key(p)] for p in posts)), "counts": counts, "methods": report,
              "median_seconds_per_posting": timing, "setup": setup([m for m in a.models.split(",") if m])}
    (HERE / ("results.json" if a.set == "test" else f"results-{a.set}.json")).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("answer key:", result["answer_key"])
    print(f"{'method':48} {'right':>12} {'no: precision, recall':>24} {'yes: precision, recall':>24}")
    show = lambda v: "  -  " if v is None else f"{v:5.1%}"
    for name, r in report.items():
        print(f"{name:48} {r['right']:>4}/{r['n']:<4} {r['share']:6.1%}   {show(r['no']['precision'])} {show(r['no']['recall'])}"
              f"          {show(r['yes']['precision'])} {show(r['yes']['recall'])}")
    print("seconds per posting:", timing)


if __name__ == "__main__":
    main()
