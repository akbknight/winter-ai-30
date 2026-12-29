"""A small model on this laptop fills in the same JSON, through Ollama's structured output.

  python model.py posting.txt [--model nemotron-3-nano:4b]
"""
import argparse
import hashlib
import json
import sys

import httpx

from rules import page

URL = "http://127.0.0.1:11434/api/chat"
ASK = """Read this job posting and fill in the JSON.
- pay_min and pay_max: the base pay range the posting states for this job, in dollars, as plain numbers: $120K a year is 120000, and $23.60 an hour is 23.6. If it states one amount, put it in both. Leave out bonuses, equity, stipends and benefits. If it states no base pay, write 0 in both.
- pay_period: "year", "hour" or "month" for that pay, or "none" if there is no pay.
- workplace: "remote" if the job can be done from home full time, "hybrid" if it mixes home and an office, "onsite" if the person works at an office or site every day, "unknown" if the posting doesn't say.

POSTING
{page}"""
PROMPT = hashlib.sha1(ASK.encode()).hexdigest()[:8]  # kept with each saved answer, so a changed prompt asks again
SCHEMA = {"type": "object", "properties": {
    "pay_min": {"type": "number"}, "pay_max": {"type": "number"},
    "pay_period": {"type": "string", "enum": ["year", "hour", "month", "none"]},
    "workplace": {"type": "string", "enum": ["remote", "hybrid", "onsite", "unknown"]}},
    "required": ["pay_min", "pay_max", "pay_period", "workplace"]}


def tidy(answer: dict) -> dict:
    """Turn the model's zeros and "none" into empty fields, and keep the range in order."""
    low, high = float(answer.get("pay_min") or 0), float(answer.get("pay_max") or 0)
    if low <= 0 and high <= 0:
        return {"pay_min": None, "pay_max": None, "pay_period": None, "workplace": answer.get("workplace") or "unknown"}
    low, high = (low or high), (high or low)
    period = answer.get("pay_period") if answer.get("pay_period") in ("year", "hour", "month") else None
    return {"pay_min": min(low, high), "pay_max": max(low, high), "pay_period": period, "workplace": answer.get("workplace") or "unknown"}


def parse(client: httpx.Client, model: str, post: dict) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": ASK.format(page=page(post))}], "format": SCHEMA, "stream": False,
            "think": False, "keep_alive": "5m", "options": {"num_ctx": 6144, "temperature": 0, "num_predict": 120}}
    r = client.post(URL, json=body, timeout=300)
    if r.status_code == 400 and "think" in r.text:
        body.pop("think")
        r = client.post(URL, json=body, timeout=300)
    r.raise_for_status()
    return tidy(json.loads(r.json()["message"]["content"]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--model", default="nemotron-3-nano:4b")
    a = ap.parse_args()
    with httpx.Client() as c:
        print(json.dumps(parse(c, a.model, {"text": open(a.file, encoding="utf-8").read()}), indent=1))
