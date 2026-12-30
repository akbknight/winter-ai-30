"""A small model on this laptop gives the same three answers, through Ollama's structured output.

  python model.py examples/posting.txt [--model nemotron-3-nano:4b]
"""
import argparse
import hashlib
import json
import sys

import httpx

from rules import page

URL = "http://127.0.0.1:11434/api/chat"
ASK = """Read this job posting and answer one question: what does it say about sponsoring a work visa (such as an H-1B) for this job?

First, copy the one sentence from the posting that best answers that, word for word, or "" if no sentence is about it.
Then answer with one of:
- "won't sponsor": the posting says the job won't sponsor a work visa, now or later, or the job needs U.S. citizenship, a green card (permanent residency), U.S.-person status under export rules (ITAR or EAR), or a security clearance (holding one or being able to get one).
- "may sponsor": the posting says visa sponsorship is available, possible or decided case by case for this job, or lists visa sponsorship as a benefit.
- "not mentioned": anything else. Asking only that you be authorized to work in the U.S. is "not mentioned", and so is an equal opportunity statement that lists citizenship status, a note about E-Verify, or "sponsor" in another sense (a company-sponsored benefit, an executive sponsor).
If the posting says both "won't sponsor" and "may sponsor", answer "won't sponsor".

POSTING
{page}"""
PROMPT = hashlib.sha1(ASK.encode()).hexdigest()[:8]  # kept with each saved answer, so a changed prompt asks again
# The model answers in words that can't be misread ("no" alone read to small models as "nothing about it"),
# and quotes its sentence before it answers.
WORDS = {"won't sponsor": "no", "may sponsor": "yes", "not mentioned": "not said"}
SCHEMA = {"type": "object", "properties": {
    "quote": {"type": "string"},
    "answer": {"type": "string", "enum": list(WORDS)}},
    "required": ["quote", "answer"]}


def ask(client: httpx.Client, model: str, post: dict) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": ASK.format(page=page(post))}], "format": SCHEMA, "stream": False,
            "think": False, "keep_alive": "5m", "options": {"num_ctx": 6144, "temperature": 0, "num_predict": 200}}
    r = client.post(URL, json=body, timeout=300)
    if r.status_code == 400 and "think" in r.text:
        body.pop("think")
        r = client.post(URL, json=body, timeout=300)
    r.raise_for_status()
    try:
        got = json.loads(r.json()["message"]["content"])
    except json.JSONDecodeError:  # a quote cut off by the length limit
        return {"stance": "not said", "quote": "", "broken": True}
    return {"stance": WORDS.get(got.get("answer"), "not said"), "quote": got.get("quote") or ""}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--model", default="nemotron-3-nano:4b")
    a = ap.parse_args()
    title, _, rest = open(a.file, encoding="utf-8").read().partition("\n")
    with httpx.Client() as c:
        print(json.dumps(ask(c, a.model, {"title": title, "location": "", "text": rest}), ensure_ascii=False, indent=1))
