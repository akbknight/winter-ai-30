"""Run the phrase list over every U.S. posting and count the answers by kind of job.

  python census.py [files...]       default: the same files as prepare.py; writes census.json

The kind of job comes from words in the title, first match wins, so "Data Analyst Intern" is early career.
The test caught the phrase list misreading four kinds of sentence that some employers put on every posting. Here those
postings get the answer the test's answer key gives that sentence, and census.json says how many there were.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import prepare
import rules

HERE = Path(__file__).resolve().parent
KINDS = [
    ("Early career: interns and new graduates", r"\bintern\b|internship|new grad|\bgraduate\b|entry[- ]level|early career|\bco-?op\b|apprentice"),
    ("Analysts and data scientists", r"analyst|analytics|data scien|business intelligence|\bBI\b"),
    ("Engineers and developers", r"engineer|developer|\bSRE\b|devops|programmer|architect"),
    ("Sales and account managers", r"\bsales\b|account (?:executive|manager|director)|business development|\bSDR\b|\bBDR\b"),
    ("Product and design", r"product manager|product owner|product lead|design"),
    ("Finance and accounting", r"financ|accountant|accounting|controller|\btax\b|audit|treasury|FP&A|payroll"),
    ("Marketing and communications", r"marketing|brand|content|\bSEO\b|communications|social media"),
    ("Operations and programs", r"operations|\bops\b|supply chain|logistics|program manager|project manager|procurement"),
    ("People and recruiting", r"recruit|talent|\bpeople\b|\bHR\b|human resources"),
    ("Health care", r"nurse|clinical|physician|medical|therap|pharmac|\bRN\b|\bLPN\b|dental|patient"),
]
KINDS = [(name, re.compile(rx, re.I)) for name, rx in KINDS]
# (what the sentence says, how to spot it, what the phrase list answers, what the answer key says)
KNOWN = [
    ("we sponsor visas, though not for every role", re.compile(r"(?:not|n't) able to successfully sponsor", re.I), "no", "yes"),
    ("an offer may depend on export authorization 'without sponsorship for an export license'",
     re.compile(r"without sponsorship for an export licen", re.I), "no", "not said"),
    ("may not be able to support future H-1B sponsorship", re.compile(r"support future h-?1-?b sponsorship", re.I), "yes", "no"),
    ("does not require a security clearance", re.compile(r"(?:does|do|will) not require (?:a |an )?(?:\w+ )?(?:security )?clearance", re.I), "no", "not said"),
]


def read(post: dict) -> tuple[str, str, str | None]:
    """The phrase list's answer and sentence, put right where the sentence is one of the four known misreadings."""
    answer, quote = rules.stance(post)
    for what, rx, wrong, right in KNOWN:
        if answer == wrong and rx.search(quote):
            return right, quote, what
    return answer, quote, None


def kind(title: str) -> str:
    return next((name for name, rx in KINDS if rx.search(title)), "Everything else")


def half(counts: Counter) -> int:
    """How few employers it takes to make up half of these postings."""
    total, run = sum(counts.values()), 0
    for n, (_, v) in enumerate(counts.most_common(), 1):
        run += v
        if run * 2 >= total:
            return n
    return 0


def main(files: list[Path]) -> None:
    posts = prepare.load(files)
    table = defaultdict(Counter)
    why = Counter()
    per_employer = defaultdict(Counter)
    why_at = defaultdict(Counter)
    raw, fixed, fixed_at = Counter(), Counter(), defaultdict(set)
    no_sponsor_word = 0  # no's for citizenship, a clearance or export rules where "sponsor", "visa" and the like never appear
    for p in posts:
        answer, quote, what = read(p)
        raw[rules.stance(p)[0]] += 1
        if what:
            fixed[what] += 1
            fixed_at[what].add((p["system"], p["board"]))
        per_employer[(p["system"], p["board"])][answer] += 1
        table[kind(p["title"])][answer] += 1
        table["All U.S. postings"][answer] += 1
        if answer == "no":
            reason = "sponsorship" if rules.STRONG.search(quote) else "citizenship, clearance or export rules"
            why[reason] += 1
            why_at[reason][(p["system"], p["board"])] += 1
            if reason != "sponsorship" and not rules.STRONG.search(rules.page(p)):
                no_sponsor_word += 1
    out = {"postings": len(posts), "employers": len(per_employer), "no_because": dict(why),
           "citizenship_no_with_no_sponsorship_word_anywhere": no_sponsor_word,
           "employers_behind_the_no": {r: {"employers": len(c), "fewest_making_half": half(c)} for r, c in why_at.items()},
           "phrase_list_alone": dict(raw),
           "known_misreadings": {w: {"postings": fixed[w], "employers": len(fixed_at[w])} for w, *_ in KNOWN},
           # Employers weigh the same here, however many postings they have up.
           "by_employer": {"with_a_no": sum(c["no"] > 0 for c in per_employer.values()),
                           "with_a_yes": sum(c["yes"] > 0 for c in per_employer.values()),
                           "never_yes_or_no": sum(c["no"] == 0 and c["yes"] == 0 for c in per_employer.values()),
                           "no_on_every_posting": sum(c["no"] == sum(c.values()) for c in per_employer.values()),
                           "median_share_no": sorted(c["no"] / sum(c.values()) for c in per_employer.values())[len(per_employer) // 2]},
           "kinds": {}}
    for name, c in sorted(table.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        out["kinds"][name] = {"n": n, **{a: c[a] for a in ("no", "yes", "not said")},
                              "share_no": round(c["no"] / n, 4), "share_yes": round(c["yes"] / n, 4)}
    (HERE / "census.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{out['postings']} U.S. postings from {out['employers']} employers; a no came from: {dict(why)}; "
          f"{no_sponsor_word} of the second kind never use a sponsorship word")
    print("by employer:", out["by_employer"], "| behind the no:", out["employers_behind_the_no"])
    print("phrase list alone:", out["phrase_list_alone"], "| put right:", out["known_misreadings"])
    for name, r in out["kinds"].items():
        print(f"{name:42} {r['n']:>6}   no {r['share_no']:6.1%}   yes {r['share_yes']:6.1%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main([Path(x) for x in sys.argv[1:]] or prepare.FILES)
