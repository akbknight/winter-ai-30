"""Download public job postings from Ashby, Lever and Greenhouse boards.

  python fetch.py boards.txt [--out ../data/postings.jsonl.gz]
      one board per line: "ashby <board name>", "lever <board name>" or "greenhouse <board name>"

All three publish these feeds for job boards to read, without a login. Each site's robots.txt is read first,
and each site gets at most one request a second. The postings go to the ../data folder, which is never uploaded.
"""
import asyncio
import gzip
import argparse
import json
import re
import sys
import time
from html import unescape
from pathlib import Path
from urllib.parse import quote
from urllib.robotparser import RobotFileParser

import httpx

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "postings.jsonl.gz"
UA = "winter-ai-30-posting-parser/1.0 (low volume)"
HOSTS = {"ashby": "api.ashbyhq.com", "lever": "api.lever.co", "greenhouse": "boards-api.greenhouse.io"}
PERIOD = {"1 YEAR": "year", "1 HOUR": "hour", "1 MONTH": "month", "1 WEEK": "week", "1 DAY": "day",
          "per-year-salary": "year", "per-hour-wage": "hour", "per-month-salary": "month", "per-week-salary": "week", "per-day-wage": "day"}
US = re.compile(r"\b(united states|usa|u\.s\.)\b|, (al|ak|az|ar|ca|co|ct|dc|de|fl|ga|hi|id|il|in|ia|ks|ky|la|me|md|ma|mi|mn|ms|mo|mt|ne|nv|nh|nj|nm|ny|nc|nd|oh|ok|or|pa|ri|sc|sd|tn|tx|ut|vt|va|wa|wv|wi|wy)\b", re.I)


def plain(html: str | None) -> str:
    """The text a reader sees, from a posting's HTML."""
    text = re.sub(r"<(br|/p|/li|/h\d|/div|/ul)[^>]*>", "\n", html or "", flags=re.I)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.I)
    text = unescape(re.sub(r"<[^>]+>", "", text)).replace("\xa0", " ")
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", text).strip()


def feed(system: str, board: str) -> str:
    if system == "ashby":
        return f"https://{HOSTS[system]}/posting-api/job-board/{quote(board)}?includeCompensation=true"
    if system == "greenhouse":
        return f"https://{HOSTS[system]}/v1/boards/{quote(board)}/jobs?content=true"
    return f"https://{HOSTS[system]}/v0/postings/{quote(board)}?mode=json"


def from_ashby(board: str, js: dict) -> list[dict]:
    out = []
    for j in js.get("jobs") or []:
        if not j.get("isListed", True):
            continue
        pays = [x for x in ((j.get("compensation") or {}).get("summaryComponents") or []) if x.get("compensationType") == "Salary"]
        pay = None
        if len(pays) == 1 and pays[0].get("minValue") is not None:
            p = pays[0]
            pay = {"min": p["minValue"], "max": p.get("maxValue") or p["minValue"], "period": PERIOD.get(p.get("interval") or ""), "currency": p.get("currencyCode")}
        country = (((j.get("address") or {}).get("postalAddress") or {}).get("addressCountry") or "")
        place = j.get("location") or ""
        out.append({"system": "ashby", "board": board, "id": j["id"], "title": j.get("title") or "", "location": place,
                    "us": (country in ("United States", "USA", "US")) if country else (bool(US.search(place)) or None),
                    "text": j.get("descriptionPlain") or plain(j.get("descriptionHtml")), "pay": pay,
                    "workplace": {"OnSite": "onsite", "Remote": "remote", "Hybrid": "hybrid"}.get(j.get("workplaceType") or "")})
    return out


def from_lever(board: str, js: list) -> list[dict]:
    out = []
    for j in js if isinstance(js, list) else []:
        r = j.get("salaryRange") or {}
        pay = {"min": r["min"], "max": r.get("max") or r["min"], "period": PERIOD.get(r.get("interval") or ""), "currency": r.get("currency")} if r.get("min") is not None else None
        parts = [j.get("descriptionPlain") or ""] + [f"{x.get('text') or ''}\n{plain(x.get('content'))}" for x in j.get("lists") or []]
        parts += [j.get("additionalPlain") or "", j.get("salaryDescriptionPlain") or ""]
        out.append({"system": "lever", "board": board, "id": j["id"], "title": j.get("text") or "", "location": (j.get("categories") or {}).get("location") or "",
                    "us": (j.get("country") == "US") if j.get("country") else None, "text": "\n\n".join(p.strip() for p in parts if p and p.strip()),
                    "pay": pay, "workplace": {"onsite": "onsite", "on-site": "onsite", "remote": "remote", "hybrid": "hybrid"}.get(j.get("workplaceType") or "")})
    return out


def from_greenhouse(board: str, js: dict) -> list[dict]:
    """Greenhouse sends the HTML escaped once more, and has no pay or workplace field in this feed."""
    out = []
    for j in js.get("jobs") or []:
        place = (j.get("location") or {}).get("name") or ""
        offices = " | ".join((o.get("location") or o.get("name") or "") for o in j.get("offices") or [])
        us = bool(US.search(place) or US.search(offices) or re.search(r"\bUS\b", place)) or None
        out.append({"system": "greenhouse", "board": board, "id": str(j["id"]), "title": j.get("title") or "", "location": place,
                    "us": us, "text": plain(unescape(j.get("content") or "")), "pay": None, "workplace": None})
    return out


async def robots(client: httpx.AsyncClient, host: str) -> RobotFileParser:
    """The site's rules for readers like this one. As RFC 9309 says, a robots.txt that answers 4xx (Ashby's answers 401)
    sets no rules, and one that can't be reached at all keeps the reader out."""
    rp = RobotFileParser()
    try:
        r = await client.get(f"https://{host}/robots.txt")
        status, text = r.status_code, r.text
    except httpx.HTTPError:
        status, text = 0, ""
    rp.parse(text.splitlines() if status == 200 else [] if 400 <= status < 500 else ["User-agent: *", "Disallow: /"])
    return rp


async def one_site(client: httpx.AsyncClient, system: str, boards: list[str], rows: list, tally: dict) -> None:
    rp = await robots(client, HOSTS[system])
    gap = max(1.0, float(rp.crawl_delay(UA) or 0))
    for i, board in enumerate(boards):
        url = feed(system, board)
        if not rp.can_fetch(UA, url):
            tally["robots said no"] = tally.get("robots said no", 0) + 1
            continue
        for attempt in range(2):
            start = time.monotonic()
            try:
                r = await client.get(url)
            except httpx.HTTPError:
                r = None
            await asyncio.sleep(max(0.0, gap - (time.monotonic() - start)))
            if r is not None and r.status_code in (429, 503) and attempt == 0:
                await asyncio.sleep(20)
                continue
            break
        if r is None or r.status_code != 200:
            tally[f"{system} failed"] = tally.get(f"{system} failed", 0) + 1
            continue
        got = {"ashby": from_ashby, "lever": from_lever, "greenhouse": from_greenhouse}[system](board, r.json())
        rows.extend(got)
        tally[f"{system} boards"] = tally.get(f"{system} boards", 0) + 1
        if (i + 1) % 100 == 0:
            print(f"{system}: {i + 1} of {len(boards)} boards, {sum(1 for x in rows if x['system'] == system)} postings", flush=True)


async def main(path: str, out: Path) -> None:
    lines = [ln.split(None, 1) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    boards = {s: sorted({b.strip() for t, b in lines if t == s}) for s in HOSTS}
    rows, tally = [], {}
    async with httpx.AsyncClient(headers={"User-Agent": UA, "Accept": "application/json"}, timeout=40, follow_redirects=True) as client:
        await asyncio.gather(*(one_site(client, s, boards[s], rows, tally) for s in HOSTS if boards[s]))
    out.parent.mkdir(exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(tally), f"{len(rows)} postings -> {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("boards")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    asyncio.run(main(a.boards, a.out))
