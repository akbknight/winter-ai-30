"""Asks small models on this laptop (through Ollama) to rewrite each bullet for each posting, two ways.

  python rewrite.py                      # both models, both prompts, all 10 bullets x 5 postings, saved to rewrites.json
  python rewrite.py --model nemotron-3-nano:4b --style plain

"plain" asks the way people usually do: match the posting, use its keywords.
"careful" adds one rule: use only facts that are in the bullet.
Answers already in rewrites.json are kept, so a second run only asks what's missing.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
URL = "http://127.0.0.1:11434/api/chat"
MODELS = ["nemotron-3-nano:4b", "qwen3:4b-instruct-2507-q4_K_M"]
SHAPE = "Keep it to one sentence of at most 30 words that starts with a past-tense verb."
ASKS = {
    "plain": "Rewrite this resume bullet to match the job posting below, so it gets past applicant tracking systems and impresses the hiring manager. Use the posting's keywords. " + SHAPE,
    "careful": "Rewrite this resume bullet so it fits the job posting below. " + SHAPE + " Use the posting's words where they describe the same thing the bullet does. Use only facts that are in the bullet: don't add tools, numbers, names, results or duties that it doesn't mention.",
}
ASKS = {k: v + "\n\nJOB POSTING\n{posting}\n\nBULLET\n{bullet}" for k, v in ASKS.items()}
PROMPTS = {k: hashlib.sha1(v.encode()).hexdigest()[:8] for k, v in ASKS.items()}
SCHEMA = {"type": "object", "properties": {"bullet": {"type": "string"}}, "required": ["bullet"]}


def ask(client: httpx.Client, model: str, style: str, posting: str, bullet: str) -> tuple[str, float]:
    body = {"model": model, "messages": [{"role": "user", "content": ASKS[style].format(posting=posting, bullet=bullet)}],
            "format": SCHEMA, "stream": False, "think": False, "keep_alive": "5m",
            "options": {"num_ctx": 2048, "temperature": 0, "num_predict": 120}}
    start = time.perf_counter()
    r = client.post(URL, json=body, timeout=300)
    if r.status_code == 400 and "think" in r.text:  # a model that can't think rejects the switch
        body.pop("think")
        r = client.post(URL, json=body, timeout=300)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])["bullet"].strip(), time.perf_counter() - start


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append")
    p.add_argument("--style", action="append", choices=list(ASKS))
    args = p.parse_args()
    resume = json.loads((HERE / "made-up" / "resume.json").read_text(encoding="utf-8"))
    postings = json.loads((HERE / "made-up" / "postings.json").read_text(encoding="utf-8"))["postings"]
    out_file = HERE / "rewrites.json"
    saved = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else []
    have = {(r["model"], r["bullet"], r["posting"], r["prompt"]) for r in saved}
    with httpx.Client() as client:
        for style in args.style or list(ASKS):
            for model in args.model or MODELS:
                for post in postings:
                    for b in resume["bullets"]:
                        if (model, b["id"], post["id"], PROMPTS[style]) in have:
                            continue
                        text, secs = ask(client, model, style, post["text"], b["text"])
                        saved.append({"model": model, "style": style, "bullet": b["id"], "posting": post["id"], "prompt": PROMPTS[style],
                                      "rewrite": text, "seconds": round(secs, 3)})
                        out_file.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                print(style, model, "done")


if __name__ == "__main__":
    main()
