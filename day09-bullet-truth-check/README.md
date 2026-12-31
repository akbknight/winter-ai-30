# Day 9: rewriting resume bullets for a job, with a truth check

Ask a small AI model on a laptop to make a resume bullet "match the job posting" and "use the posting's keywords", and it makes things up: Nemotron 3 Nano 4B did in 44 of 50 rewrites and Qwen3 4B in 48 of 50, mostly by swapping the person's real tools and work for the ones the posting asks for. Told to use only the bullet's facts, the two made up 1 thing in 100 rewrites and nearly stopped rewriting: Qwen copied 46 of 50 bullets word for word, and Nemotron dropped a number, tool or method from 18.

A checker that compares each rewrite with its bullet caught 86 of the 93 made-up rewrites and never flagged a true one. A plain word diff (flag any word the bullet doesn't have) caught all 93 but also flagged 11 of the 107 true rewrites, so it's the safer check if one made-up claim is worse than a false alarm. Neither check made rewriting worth it: the 14 plain-prompt rewrites that passed the checker were about as close to the posting as the bullets they replaced, and 6 of them still said something the bullet doesn't. Leaving the bullet as it was, the simplest method, did best.

![How often each method says something the bullet doesn't, and drops a number, tool or method it has](rewrites.png)

| Method, 50 bullets each | Says something the bullet doesn't | Drops a number, tool or method | Copied word for word | Words shared with the posting, per bullet |
|---|---|---|---|---|
| True bullet, unchanged | 0 | 0 | 50 | 0.52 |
| Nemotron 3 Nano 4B, careful prompt | 1 | 18 | 27 | 0.56 |
| Qwen3 4B, careful prompt | 0 | 0 | 46 | 0.5 |
| Nemotron 3 Nano 4B, plain prompt | 44 | 36 | 5 | 6.16 |
| Qwen3 4B, plain prompt | 48 | 45 | 1 | 8.78 |
| Nemotron 3 Nano 4B, plain prompt, then the checker | 3 | 0 | | 0.5 |
| Qwen3 4B, plain prompt, then the checker | 3 | 0 | | 0.58 |

"Then the checker" keeps a rewrite only when the checker finds nothing added and nothing dropped, and uses the true bullet otherwise. It kept 9 of Nemotron's 50 rewrites and 5 of Qwen's. "Words shared with the posting" counts the words a bullet has in common with its posting, leaving out short and common words.

| Check, on all 200 rewrites | Made-up rewrites caught, of 93 | True rewrites flagged, of 107 |
|---|---|---|
| The checker (`truth.py`) | 86 | 0 |
| Any new word | 93 | 11 |
| New numbers only | 3 | 0 |

On 50 planted mistakes, made by a script from the 10 true bullets, the checker caught all 10 changed numbers, all 10 tools not on the resume, all 10 tools from another bullet and all 10 bigger roles, and none of the 10 new results written without a number ("which improved decisions across the company"). The word diff caught all 50, and the number check only the 10 numbers.

A rewrite took 0.41 seconds (median) on the laptop's RTX 3070 Ti graphics card with 8 GB. Every number here is in `results.json`, which also lists the 7 made-up rewrites the checker missed.

## What it found

- With the plain prompt, the most common made-up claims were tools (Nemotron in 41 rewrites, Qwen in 44) and work the bullet doesn't describe (34 and 43). A Tableau map of bus delays turned into "ran A/B tests on promotions", and a dashboard into "lead stakeholder workshops". Qwen made up a number in 4, like "improving on-time delivery by 15%".
- The same rewrites lost what makes a bullet worth reading: 36 of Nemotron's and 45 of Qwen's dropped a number, tool or method the bullet had.
- They did move toward the posting, from 0.52 shared words per bullet to 6.16 and 8.78, mostly through the made-up tools and work. After the checker, it was 0.5 and 0.58.
- "Within 8% of actual sales" became "8% accuracy" in 4 rewrites. The number stayed and the meaning changed, so neither the checker nor the number check sees it. Those are 4 of the checker's 7 misses. The other 3 describe different work in plain words the checker doesn't track: a "daily on-time report" became a "daily sales report".
- With the careful prompt, Qwen only changed "Forecast" to "Forecasted", in 4 bullets. Nemotron shortened bullets by cutting numbers and results ("Trained 15 coworkers" became "Trained coworkers"), and once wrote "using Lean methods" for a forecast made in Python.

For HireSignal, this means picking and ordering the true bullets, and putting any rewrite through a check before a person reads it.

## How it works

- `made-up/resume.json` is a made-up analyst, Riley Chen, with 10 bullets and a list of skills. `made-up/postings.json` has 5 made-up postings, each asking for some things Riley has and some Riley doesn't.
- `rewrite.py` asks each model to rewrite each bullet for each posting, with two prompts (the exact words are in the script). "plain" asks the way people usually do: match the posting, use its keywords. "careful" adds one rule: use only facts that are in the bullet. Both run at temperature 0 with JSON output through Ollama, and the answers are saved in `rewrites.json`.
- `truth.py` is the checker, and it uses no model. It lists what a rewrite adds: numbers (digits, words like "three", amounts like "$1.5M"), tools and methods from `terms.json` (with the ways each one gets written, and whether the resume has it elsewhere), words that make the role bigger ("led", "owned") and capitalized names. It also lists the numbers, tools and methods a rewrite drops.
- `evaluate.py` scores everything against the hand labels in `labels.json` and writes `results.json`. `plot.py` draws the chart.

## The labels

One reader labeled the 200 rewrites: Claude, the AI that wrote this project, reading each rewrite next to its bullet with the checker's flags in view. A rewrite is made up if it says anything the bullet doesn't: a tool or method, work, a result, a number or a bigger role. A rewrite that only drops facts isn't made up; `evaluate.py` counts drops on its own. The checker was finished before anyone read the 100 plain-prompt rewrites, and it didn't change after.

## Run it

```
pip install -r requirements.txt
python -m pytest -q
python truth.py "Trained 15 coworkers to read the sales dashboard." "Led 20 coworkers in Tableau training."
python rewrite.py      # needs Ollama and: ollama pull nemotron-3-nano:4b, ollama pull qwen3:4b-instruct-2507-q4_K_M
python evaluate.py
python plot.py
```

`rewrite.py` keeps every answer in `rewrites.json` and asks only for what's missing, so with the saved file it asks nothing. To check your own rewrite, give `truth.py` the bullet and then the rewrite.

## Data and license

Everything in `made-up/` was written for this test: the person, the employers, the bullets and the postings. None of it comes from a real resume or a real posting. The models ran on the laptop through [Ollama](https://ollama.com): [Nemotron 3 Nano 4B](https://ollama.com/library/nemotron-3-nano) under the NVIDIA Open Model License, which allows commercial use and leaves the outputs to the user, and [Qwen3 4B Instruct 2507](https://ollama.com/library/qwen3) under the Apache 2.0 license. `ollama show --license` prints both.

## Limits

- One reader labeled the rewrites, with the checker's flags in view, and the same reader wrote the checker. A second reader could draw the line between a fair paraphrase and new work differently.
- One made-up person, 10 bullets and 5 postings: 50 rewrites per method, so a few rewrites either way move a share by several points.
- The postings ask on purpose for things the person doesn't have. Postings closer to the resume give a model less to make up.
- Two small models, two prompts, temperature 0, no examples in the prompt. Bigger models, or a prompt with examples, may do better.
- The checker only knows the tools and methods in `terms.json`. A tool missing from that list, new work or a new result in plain words, or a changed meaning gets through.
- Shared words are a rough measure of fit. They don't show whether a recruiter or an applicant tracking system would rank a bullet higher.
