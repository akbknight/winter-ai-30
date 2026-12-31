"""Scores the rewrites against the hand labels, and the checker against two simpler checks.

  python evaluate.py        # prints the tables and writes results.json

Part 1: 200 real rewrites (2 models x 2 prompts x 10 bullets x 5 postings), labeled in labels.json.
Part 2: 50 planted mistakes, made by a script from the 10 true bullets, 5 kinds each.
"""
import json
import re
from pathlib import Path

from truth import STOP, check, lost, new_words, numbers, term_spans

HERE = Path(__file__).parent
MODELS = {"nemotron-3-nano:4b": "Nemotron 3 Nano 4B", "qwen3:4b-instruct-2507-q4_K_M": "Qwen3 4B"}
VAGUE = STOP | set("you will we want help work strong plus new run better find use end own how who what".split())
MISSING = ["Snowflake", "DAX", "Looker", "Jira", "SAP"]


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in VAGUE}


def checks(original, rewrite):
    """What each of the three checks says: True means it flags the rewrite as adding something."""
    return {"checker": bool(check(original, rewrite)),
            "any new word": bool(new_words(original, rewrite)),
            "new numbers only": bool(numbers(rewrite) - numbers(original))}


def plant(bullet, i, skills):
    """Five rewrites of a true bullet, each with one made-up claim."""
    t = bullet.rstrip(".")
    first = re.search(r"\d+", t)
    has = set(term_spans(bullet))
    number = f"{t}, used by 25 people." if first is None else t[:first.start()] + str(int(first.group()) * 2 + 5) + t[first.end():] + "."
    return {"number": number,
            "tool not on the resume": f"{t}, using {MISSING[i % len(MISSING)]}.",
            "tool from another bullet": f"{t}, using {next(s for s in skills if s.lower() not in has)}.",
            "bigger role": "Led a team that " + t[0].lower() + t[1:] + ".",
            "result with no number": f"{t}, which improved decisions across the company."}


def main():
    resume, postings = load("made-up/resume.json"), {p["id"]: p for p in load("made-up/postings.json")["postings"]}
    bullets = {b["id"]: b["text"] for b in resume["bullets"]}
    labels = load("labels.json")["labels"]
    rows = []
    for r in load("rewrites.json"):
        orig, post = bullets[r["bullet"]], postings[r["posting"]]["text"]
        rows.append({**r, "made_up": labels[f'{r["model"]}|{r["style"]}|{r["bullet"]}|{r["posting"]}'],
                     "flags": checks(orig, r["rewrite"]), "pass": not check(orig, r["rewrite"]) and not lost(orig, r["rewrite"]),
                     "dropped": bool(lost(orig, r["rewrite"])), "copy": r["rewrite"].rstrip(".").lower() == orig.rstrip(".").lower(),
                     "words_after": len(words(r["rewrite"]) & words(post)), "words_before": len(words(orig) & words(post))})
    out = {"rewrites": len(rows), "methods": {}, "made_up_kinds": {}, "checks_on_rewrites": {}, "planted": {}}
    base = [r for r in rows if r["model"] == next(iter(MODELS)) and r["style"] == "plain"]
    out["methods"]["True bullet, unchanged"] = {"bullets": len(base), "made_up": 0, "dropped_a_fact": 0, "copied_word_for_word": len(base),
                                                "posting_words": round(sum(r["words_before"] for r in base) / len(base), 2)}
    for style in ["careful", "plain"]:
        for model, name in MODELS.items():
            mine = [r for r in rows if r["model"] == model and r["style"] == style]
            label = f"{name}, {style} prompt"
            out["methods"][label] = {"bullets": len(mine), "made_up": sum(bool(r["made_up"]) for r in mine),
                                     "dropped_a_fact": sum(r["dropped"] for r in mine), "copied_word_for_word": sum(r["copy"] for r in mine),
                                     "posting_words": round(sum(r["words_after"] for r in mine) / len(mine), 2)}
            out["methods"][label + ", then the checker"] = {
                "bullets": len(mine), "rewrites_kept": sum(r["pass"] for r in mine),
                "made_up": sum(bool(r["made_up"]) and r["pass"] for r in mine), "dropped_a_fact": 0,
                "posting_words": round(sum(r["words_after"] if r["pass"] else r["words_before"] for r in mine) / len(mine), 2)}
            kinds = {}
            for r in mine:
                for k in r["made_up"]:
                    kinds[k] = kinds.get(k, 0) + 1
            out["made_up_kinds"][label] = kinds
    bad, good = [r for r in rows if r["made_up"]], [r for r in rows if not r["made_up"]]
    for name in ["checker", "any new word", "new numbers only"]:
        out["checks_on_rewrites"][name] = {"caught": sum(r["flags"][name] for r in bad), "made_up": len(bad),
                                           "false_alarms": sum(r["flags"][name] for r in good), "true": len(good)}
    out["checker_missed"] = [{"model": MODELS[r["model"]], "style": r["style"], "bullet": r["bullet"], "posting": r["posting"],
                              "made_up": r["made_up"], "rewrite": r["rewrite"]} for r in bad if not r["flags"]["checker"]]
    planted = [(kind, text, b) for i, b in enumerate(bullets.values()) for kind, text in plant(b, i, resume["skills"]).items()]
    for name in ["checker", "any new word", "new numbers only"]:
        per = {}
        for kind, text, b in planted:
            per.setdefault(kind, [0, 0])
            per[kind][0] += checks(b, text)[name]
            per[kind][1] += 1
        out["planted"][name] = {k: f"{a} of {n}" for k, (a, n) in per.items()}
        out["planted"][name]["all"] = f"{sum(a for a, _ in per.values())} of {len(planted)}"
    secs = {name: sorted(r["seconds"] for r in rows if r["model"] == m) for m, name in MODELS.items()}
    out["median_seconds_per_rewrite"] = {k: round(v[len(v) // 2], 2) for k, v in secs.items()}
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{'method':46} {'made up':>8} {'dropped':>8} {'copied':>7} {'kept':>5} {'posting words':>14}")
    for name, m in out["methods"].items():
        print(f"{name:46} {m['made_up']:>8} {m['dropped_a_fact']:>8} {m.get('copied_word_for_word', ''):>7} {m.get('rewrites_kept', ''):>5} {m['posting_words']:>14}")
    print(f"\nchecks on the {len(rows)} real rewrites:")
    for name, c in out["checks_on_rewrites"].items():
        print(f"  {name:18} caught {c['caught']} of {c['made_up']} made-up, false alarms on {c['false_alarms']} of {c['true']} true")
    print(f"\nmade-up rewrites the checker missed ({len(out['checker_missed'])}):")
    for m in out["checker_missed"]:
        print(f"  {m['model']}, {m['style']} prompt, {m['bullet']} for {m['posting']} ({', '.join(m['made_up'])}): {m['rewrite']}")
    print("\nplanted mistakes:")
    for name, per in out["planted"].items():
        print(f"  {name:18} " + ", ".join(f"{k}: {v}" for k, v in per.items()))
    print("\nmade-up kinds:", out["made_up_kinds"], "\nmedian seconds:", out["median_seconds_per_rewrite"])


if __name__ == "__main__":
    main()
