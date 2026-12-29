"""Rules: regular expressions that read the base pay and the workplace from a posting's text.

  python rules.py posting.txt       print the JSON for one posting saved as text
"""
import json
import re
import sys

MOST = 12000  # characters both methods see: the first and last 6,000 of a longer posting, since pay is often near the end

AMOUNT = r"(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
K = r"\s?([kK](?![a-zA-Z]))?"
UNIT = r"(?:\s?(?:/|per|an?)\s?(?:yr|year|hr|hour|annum|month|mo)\b)?"
RANGE = re.compile(r"\$\s?" + AMOUNT + K + UNIT + r"(?:\s?USD)?(?:\s?(?:-|\u2013|\u2014|~|to|and)\s?\$?\s?" + AMOUNT + K + UNIT + ")?")
BARE = re.compile(r"(?<![\d$.,])(\d{2,3}(?:,\d{3})(?:\.\d{2})?|\d{2,3}[kK])\s?(?:-|\u2013|\u2014|to)\s?(\d{2,3}(?:,\d{3})(?:\.\d{2})?|\d{2,3}[kK])(?![\d,])")
BIG = re.compile(r"\s?(?:million|billion|mm\b|bn\b|m\b|b\b)", re.I)
HOUR = re.compile(r"per hour|an hour|hourly|/\s?h(?:ou)?r\b|\bp/?h\b", re.I)
YEAR = re.compile(r"per year|a year|annual|per annum|yearly|/\s?y(?:ea)?r\b|salary", re.I)
MONTH = re.compile(r"per month|a month|monthly|/\s?mo(?:nth)?\b", re.I)
BASE = re.compile(r"base|salary|pay|compensation|wage|hiring range|starting|range|rate", re.I)
OTHER = re.compile(r"bonus|stipend|401|equity|relocat|sign[- ]?on|signing|reimburs|allowance|wellness|learning|tuition|referral|"
                   r"per diem|raised|funding|revenue|valuation|budget|insurance|gym|internet|home office|credit|donat|match|deals?\b", re.I)
TOTAL = re.compile(r"\bOTE\b|on[- ]target|variable|commission|total (?:cash|comp)", re.I)
ADD_ON = re.compile(r"\s*(?:\+|plus\b|and\b|with\b|,|\(|/)", re.I)
PLAUSIBLE = {"year": (15000, 1500000), "hour": (7, 500), "month": (1000, 60000)}

HYBRID = re.compile(r"\bhybrid\b(?!\s*(?:cloud|infrastructure|environment|search|architecture|systems?|deployments?|solutions?|apps?|"
                    r"approach|workloads?|networks?|vehicles?|retrieval|models? of|work of))", re.I)
NOT_HYBRID = re.compile(r"\bnot (?:a |an )?hybrid\b", re.I)
SOME_DAYS = re.compile(r"\b(?:1|2|3|4|one|two|three|four|once|twice)\s*(?:days?|times)?\s*(?:a|per|each|every)\s+week\b[^.\n]{0,40}\b(?:office|on[- ]?site|in[- ]person)|"
                       r"\b(?:office|on[- ]?site|in[- ]person)\b[^.\n]{0,40}\b(?:1|2|3|4|one|two|three|four|once|twice)\s*(?:days?|times)?\s*(?:a|per|each|every)\s+week\b", re.I)
REMOTE_NO = re.compile(r"\b(?:not|isn't|no)\s+(?:a\s+)?(?:fully\s+)?remote\b|\bnon[- ]remote\b|\bnot eligible for remote", re.I)
REMOTE_YES = re.compile(r"\b(?:fully|100%|completely|entirely)\s+remote\b|\bremote\s*(?:[-,(]\s*|in\s+(?:the\s+)?)(?:us\b|u\.s\.|usa\b|united states)|"
                        r"\b(?:role|position|job|opportunity) (?:is|can be) (?:fully )?remote\b|\bremote (?:role|position|opportunity|job)\b|"
                        r"\bwork (?:from|remotely from) anywhere\b|\bremote[- ]eligible\b|\bwork remotely\b", re.I)
# "In-person" and "in the office" turn up in culture and perks text ("collaborating in-person", "for those in the office"), so they don't count.
ONSITE = re.compile(r"\bon[- ]?site\b(?!\s+(?:interviews?|visits?|meetings?|events?|training))|\bin[- ]office\b|\b(?:5|five) days (?:a|per) week\b|"
                    r"\bfully in[- ]person\b|\bin[- ]person,? (?:role|position|job)\b", re.I)


def cut(text: str, most: int = MOST) -> str:
    return text if len(text) <= most else text[: most // 2] + "\n...\n" + text[-most // 2:]


def page(post: dict) -> str:
    """What both methods read: the title, the location line and the posting's text."""
    return f"{post.get('title') or ''}\n{post.get('location') or ''}\n\n{cut(post.get('text') or '')}"


def money(digits: str, k: str | None) -> float:
    return float(digits.replace(",", "")) * (1000 if k else 1)


def period_of(text: str, start: int, end: int, high: float) -> str | None:
    inside, after, before = text[start:end], text[end:end + 60], text[max(0, start - 60):start]
    for part in (inside, after, before):
        for words, name in ((HOUR, "hour"), (MONTH, "month"), (YEAR, "year")):
            if words.search(part):
                return name
    return "hour" if high <= 500 else "year" if high >= 15000 else None


def nearest(bit: str, last: bool = False) -> str | None:
    """Which kind of word comes first in bit (or last, when reading back from an amount): base pay, an extra, or a total."""
    hits = [(m.start(), kind) for kind, words in (("base", BASE), ("other", OTHER), ("total", TOTAL)) for m in words.finditer(bit)]
    return ((max if last else min)(hits)[1]) if hits else None


def judge(text: str, start: int, end: int) -> int:
    """The words next to an amount, on its own line, say what it is: "Base salary: $X" or "$X base" counts for it,
    "bonus of $X", "$X signing bonus" or "$X OTE" counts against it. "$X plus equity" is base pay with an extra."""
    before = text[max(0, start - 45):start].rsplit("\n", 1)[-1]
    after = re.split(r"[$()\n;|]", text[end:end + 40])[0]
    b, a = nearest(before, last=True), nearest(after)
    good = a == "base" or b == "base" or bool(BASE.search(text[max(0, start - 150):start]))
    close = a == "base" or (b == "base" and bool(BASE.search(before[-30:])))
    bad = a != "base" and (b in ("other", "total") or a == "total" or (a == "other" and not ADD_ON.match(after)))
    return 2 * good + close - 3 * bad


def pay(text: str, span: bool = True) -> dict:
    """The base pay the text states. Every dollar amount or range is scored by the words around it, and the best one wins.
    When several share the best score (one range per level or per city), the answer runs from the lowest to the highest of them."""
    text = re.sub(r"\b(?:USD\s?\$|US\$|USD\s?(?=\d))", "$", text)
    found = []
    for m, bare in [(m, False) for m in RANGE.finditer(text)] + [(m, True) for m in BARE.finditer(text)]:
        if BIG.match(text, m.end()):
            continue
        if bare:
            if not BASE.search(text[max(0, m.start() - 60):m.start()]):
                continue
            a, b = (money(x.rstrip("kK"), x[-1] in "kK") for x in (m.group(1), m.group(2)))
        else:
            a = money(m.group(1), m.group(2))
            b = money(m.group(3), m.group(4)) if m.group(3) else a
            if m.group(4) and not m.group(2) and a < 1000 <= b:
                a *= 1000
            if m.group(2) and not m.group(4) and m.group(3) and b < 1000 <= a:
                b *= 1000
        low, high = min(a, b), max(a, b)
        period = period_of(text, m.start(), m.end(), high)
        if period not in PLAUSIBLE or not (PLAUSIBLE[period][0] <= low and high <= PLAUSIBLE[period][1]):
            continue
        found.append((judge(text, m.start(), m.end()) + (low != high), -m.start(), low, high, period))
    if not found or max(f[0] for f in found) < 0:
        return {"pay_min": None, "pay_max": None, "pay_period": None}
    best = max(found)
    same = [f for f in found if f[0] == best[0] and f[4] == best[4]] if span else [best]
    return {"pay_min": min(f[2] for f in same), "pay_max": max(f[3] for f in same), "pay_period": best[4]}


def workplace(location: str, text: str) -> str:
    if re.search(r"\bhybrid\b", location, re.I):
        return "hybrid"
    if re.search(r"\bremote\b", location, re.I):
        return "remote"
    if NOT_HYBRID.search(text):
        return "onsite"
    if HYBRID.search(text) or SOME_DAYS.search(text):
        return "hybrid"
    if REMOTE_NO.search(text):
        return "onsite"
    if REMOTE_YES.search(text):
        return "remote"
    if ONSITE.search(text):
        return "onsite"
    return "unknown"


def parse(post: dict) -> dict:
    text = cut(post.get("text") or "")
    return {**pay(text), "workplace": workplace(post.get("location") or "", f"{post.get('title') or ''}\n{text}")}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(parse({"text": open(sys.argv[1], encoding="utf-8").read()}), indent=1))
