"""Lists what a rewritten resume bullet claims that the bullet it came from doesn't say.

  python truth.py "Trained 15 coworkers to read the sales dashboard." "Led a team of 20 in Tableau training."

It looks for four kinds of new claim: a number, a tool or method (from terms.json), a word that
makes the role bigger ("led", "managed"), and a name (a capitalized word the bullet doesn't have).
It can't see a new result written without a number ("which improved decisions"): a person has to.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
T = json.loads((HERE / "terms.json").read_text(encoding="utf-8"))
RESUME = json.loads((HERE / "made-up" / "resume.json").read_text(encoding="utf-8"))
TERMS = {**T["tools"], **T["methods"]}
LEAD = set(T["lead_words"])
WORDNUM = {w: float(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
WORDNUM.update({"fifteen": 15.0, "twenty": 20.0, "thirty": 30.0, "forty": 40.0, "fifty": 50.0, "hundred": 100.0, "dozen": 12.0})
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}
NUM = re.compile(r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)(?:\s*(k|thousand|m|million)\b)?", re.I)
STOP = set("a an the and or of to in on for with by from at as is was were be been that this it its their our your into over about across each per than".split())


def numbers(text: str) -> set[float]:
    found = {float(m.group(1).replace(",", "")) * SCALE.get((m.group(2) or "").lower(), 1) for m in NUM.finditer(text)}
    found |= {WORDNUM[w] for w in re.findall(r"[a-z]+", text.lower()) if w in WORDNUM and w != "zero"}
    return found


def term_spans(text: str) -> dict[str, list[tuple[int, int]]]:
    low, out = text.lower(), {}
    for name, ways in TERMS.items():
        for way in ways:
            for m in re.finditer(r"(?<![\w-])" + re.escape(way) + r"(?![\w-])", low):
                out.setdefault(name, []).append(m.span())
    return out


def on_resume(term: str) -> bool:
    if term in {s.lower() for s in RESUME["skills"]}:
        return True
    return any(term in term_spans(b["text"]) for b in RESUME["bullets"])


def names(text: str, skip: list[tuple[int, int]]) -> set[str]:
    out = set()
    for m in re.finditer(r"[A-Z][A-Za-z]+", text):
        before = text[:m.start()].rstrip()
        if not before or before.endswith((".", ":", ";")) or any(a <= m.start() < b for a, b in skip):
            continue  # first word of a sentence, or part of a tool's name
        out.add(m.group())
    return out


def check(original: str, rewrite: str) -> list[dict]:
    """Every claim in the rewrite that the original bullet doesn't make."""
    claims = [{"kind": "number", "what": f"{n:g}"} for n in sorted(numbers(rewrite) - numbers(original))]
    old_terms, new_terms = term_spans(original), term_spans(rewrite)
    for term in sorted(set(new_terms) - set(old_terms)):
        claims.append({"kind": "tool", "what": term, "on_resume": on_resume(term)})
    words = set(re.findall(r"[a-z]+", rewrite.lower())) - set(re.findall(r"[a-z]+", original.lower()))
    claims += [{"kind": "lead", "what": w} for w in sorted(words & LEAD)]
    skip = [s for spans in new_terms.values() for s in spans]
    claims += [{"kind": "name", "what": n} for n in sorted(names(rewrite, skip)) if n.lower() not in original.lower()]
    return claims


def lost(original: str, rewrite: str) -> list[dict]:
    """Numbers, tools and methods the bullet has that the rewrite dropped."""
    out = [{"kind": "number", "what": f"{n:g}"} for n in sorted(numbers(original) - numbers(rewrite))]
    return out + [{"kind": "tool", "what": t} for t in sorted(set(term_spans(original)) - set(term_spans(rewrite)))]


def new_words(original: str, rewrite: str) -> set[str]:
    """The simple method: every word in the rewrite that the original doesn't have."""
    old = set(re.findall(r"[a-z0-9]+", original.lower()))
    return {w for w in re.findall(r"[a-z0-9]+", rewrite.lower()) if w not in old and w not in STOP}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    found = check(sys.argv[1], sys.argv[2])
    for c in found:
        extra = "" if c["kind"] != "tool" else (" (on the resume elsewhere)" if c["on_resume"] else " (not on the resume at all)")
        print(f"new {c['kind']}: {c['what']}{extra}")
    for c in lost(sys.argv[1], sys.argv[2]):
        print(f"dropped {c['kind']}: {c['what']}")
    if not found:
        print("nothing new")
