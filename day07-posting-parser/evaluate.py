"""Score the rules and the local models on postings they never saw, against what each employer entered.

  python evaluate.py [--set test] [--models nemotron-3-nano:4b,qwen3:4b-instruct-2507-q4_K_M]

Answers are kept in ../data/answers.jsonl, so a second run only asks for what is missing.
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
TOO_HOT, COOL_AGAIN = 87, 80  # the card's own target is 87 C; the laptop runs with its lid closed


def pay_outcome(guess: dict, truth: dict) -> str:
    if guess["pay_min"] is None:
        return "said none"
    close = lambda a, b: abs(a - b) <= 0.005 * max(b, 1)
    if close(guess["pay_min"], truth["min"]) and close(guess["pay_max"], truth["max"]):
        return "right" if guess["pay_period"] == truth["period"] else "right numbers, wrong period"
    return "wrong numbers"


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
    out, seconds, todo = {}, [], [p for p in posts if (name, model.PROMPT, p["id"]) not in cache]
    with httpx.Client() as client:
        for i, p in enumerate(todo):
            if i % 10 == 0 and heat() >= TOO_HOT:
                print(f"  card at {heat()} C, resting", flush=True)
                t = time.time()
                while heat() > COOL_AGAIN and time.time() - t < 180:  # at most 3 minutes, in case something else keeps the card warm
                    time.sleep(15)
            start = time.perf_counter()
            try:
                a = model.parse(client, name, p)
            except (httpx.HTTPError, json.JSONDecodeError, KeyError, ValueError) as e:
                a = {"pay_min": None, "pay_max": None, "pay_period": None, "workplace": "unknown", "error": str(e)[:200]}
            took = time.perf_counter() - start
            cache[(name, model.PROMPT, p["id"])] = {"answer": a, "seconds": took}
            with open(DATA / "answers.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"model": name, "prompt": model.PROMPT, "id": p["id"], "answer": a, "seconds": round(took, 3)}) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {name}: {i + 1} of {len(todo)}", flush=True)
        if todo:
            httpx.post(model.URL.replace("/chat", "/generate"), json={"model": name, "keep_alive": 0}, timeout=60)  # frees the card
    for p in posts:
        out[p["id"]] = cache[(name, model.PROMPT, p["id"])]["answer"]
        seconds.append(cache[(name, model.PROMPT, p["id"])]["seconds"])
    return out, seconds


def score(posts: list[dict], guesses: dict) -> dict:
    pay = [p for p in posts if p["for_pay"]]
    place = [p for p in posts if p["for_workplace"]]
    pays = Counter(pay_outcome(guesses[p["id"]], p["pay"]) for p in pay)
    answered = [p for p in place if guesses[p["id"]]["workplace"] != "unknown"]
    right = sum(guesses[p["id"]]["workplace"] == p["workplace"] for p in place)
    return {"pay": {"n": len(pay), "right": pays["right"], "share": round(pays["right"] / max(len(pay), 1), 4), "outcomes": dict(pays)},
            "workplace": {"n": len(place), "right": right, "share": round(right / max(len(place), 1), 4), "answered": len(answered),
                          "right_when_answered": round(right / max(len(answered), 1), 4),
                          "confusion": dict(Counter(f"{p['workplace']} -> {guesses[p['id']]['workplace']}" for p in place))}}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="test", choices=["dev", "test"])
    ap.add_argument("--models", default="nemotron-3-nano:4b,qwen3:4b-instruct-2507-q4_K_M")
    a = ap.parse_args()
    posts = [json.loads(line) for line in open(DATA / f"{a.set}.jsonl", encoding="utf-8")]
    cache = {}
    if (DATA / "answers.jsonl").exists():
        for line in open(DATA / "answers.jsonl", encoding="utf-8"):
            r = json.loads(line)
            cache[(r["model"], r.get("prompt"), r["id"])] = {"answer": r["answer"], "seconds": r["seconds"]}
    start = time.perf_counter()
    by_rules = {p["id"]: rules.parse(p) for p in posts}
    rule_seconds = (time.perf_counter() - start) / max(len(posts), 1)
    methods = {"rules": by_rules}
    timing = {"rules": round(rule_seconds, 5)}
    for name in [m for m in a.models.split(",") if m]:
        got, seconds = answers_for(name, posts, cache)
        methods[name] = got
        timing[name] = round(sorted(seconds)[len(seconds) // 2], 3)  # the saved answers keep 3 decimals
        methods[f"rules, then {name}"] = {i: {**({k: got[i][k] for k in ("pay_min", "pay_max", "pay_period")} if by_rules[i]["pay_min"] is None else
                                                  {k: by_rules[i][k] for k in ("pay_min", "pay_max", "pay_period")}),
                                               "workplace": by_rules[i]["workplace"] if by_rules[i]["workplace"] != "unknown" else got[i]["workplace"]}
                                           for i in got}
    place = [p for p in posts if p["for_workplace"]]
    most = Counter(p["workplace"] for p in place).most_common(1)[0][0] if place else "hybrid"
    methods[f'always "{most}"'] = {p["id"]: {"pay_min": None, "pay_max": None, "pay_period": None, "workplace": most} for p in posts}
    report = {name: score(posts, g) for name, g in methods.items()}
    counts = json.loads((DATA / "counts.json").read_text(encoding="utf-8"))
    result = {"set": a.set, "counts": counts, "methods": report, "median_seconds_per_posting": timing,
              "setup": setup([m for m in a.models.split(",") if m])}
    (HERE / ("results.json" if a.set == "test" else f"results-{a.set}.json")).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{'method':48} {'pay right':>14} {'workplace right':>16} {'when answered':>14}")
    for name, r in report.items():
        print(f"{name:48} {r['pay']['right']:>5}/{r['pay']['n']:<4} {r['pay']['share']:6.1%} {r['workplace']['right']:>5}/{r['workplace']['n']:<4} {r['workplace']['share']:6.1%} {r['workplace']['right_when_answered']:>10.1%}")
    print("seconds per posting:", timing)


if __name__ == "__main__":
    main()
