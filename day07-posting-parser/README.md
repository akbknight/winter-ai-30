# Day 7: a job posting turned into clean JSON

Can a page of rules read the base pay and the workplace out of a job posting as well as a small AI model running on a laptop? For pay, about as well: on 200 postings from employers that nothing here was built on, the rules got 87.0% exactly right, NVIDIA's Nemotron 3 Nano 87.5% and Qwen3 4B 88.0%, and rules first with a model only where the rules found no pay got 89.5%. For remote, hybrid or on-site, Nemotron won with 70.5%, against 39.5% for the rules and 47.0% for always guessing on-site.

The rules also looked better than they were: on the 60 building-set postings I tuned the pay rules on, they got 59 right.

![Right, wrong and no answer for each method, for pay and for the workplace](parser.png)

| Method | Pay right | Workplace right | Workplace, when it answered | Seconds a posting |
|---|---|---|---|---|
| Rules | 87.0% | 39.5% | 84.0% | 0.002 |
| Nemotron 3 Nano 4B | 87.5% | 70.5% | 74.2% | 0.883 |
| Rules, then Nemotron | 89.5% | 70.5% | 74.2% | |
| Qwen3 4B Instruct | 88.0% | 58.5% | 76.0% | 0.905 |
| Rules, then Qwen | 89.5% | 60.0% | 76.9% | |
| Always "on-site" | | 47.0% | 47.0% | |

200 postings for each question, from 246 employers' job boards that were only used for this test. Seconds are medians, on a laptop's RTX 3070 Ti graphics card with 8 GB. All of it is in `results.json`; the same scores on the building set are in `results-dev.json`.

## What it found

- Rules tuned on a few dozen postings don't carry over as well as they look. Each fix for one employer's wording ("OTE", "USD$", "/yr" between two amounts) got the building set closer to perfect, 59 of 60, and new employers to 174 of 200.
- The rules and the models miss different postings, so they do better together: rules first, then a model where the rules found no pay, got 179 of 200.
- On the workplace the rules are careful and the models aren't. When the rules answer, they're right 84.0% of the time, but they answered 94 of 200. Nemotron answered 190 and was right on 74.2% of those. Its most common mistake was calling a hybrid job on-site, 31 times.
- The rules take about 2 milliseconds a posting. The models took 0.883 and 0.905 seconds.

## How it works

- `fetch.py` reads public job feeds from [Ashby](https://developers.ashbyhq.com/docs/public-job-posting-api) and [Lever](https://github.com/lever/postings-api), two hiring systems that publish their customers' open jobs for job boards to read, without a login. It keeps each posting's title, location and text, plus two things the employer picked in its own hiring system: the base pay range and the workplace. Those two fields are the answer key. It reads each site's robots.txt first and asks each site for one feed a second.
- `prepare.py` keeps postings in the US with at least 300 characters of text. A posting goes into the pay test when its employer entered a base pay in US dollars, by the year or by the hour, and both numbers appear somewhere in its text. That check already knows the answer and only looks for it; it never has to pick a range out of the text. A posting goes into the workplace test when its employer picked remote, hybrid or on-site. Each employer goes wholly to the building set (about a third) or the test set, and no employer has more than 8 postings in either test, so one company's template can't decide the score.
- `rules.py` finds every dollar amount and range ("$120K", "USD$23.60", "$150,000/yr to $220,000/yr", or a bare "90,000 - 110,000" right after "salary range"), skips amounts followed by "million", and takes the period from the words next to it ("per hour", "a year", "salary") or, failing that, from the size. Then the nearest word on the same line says what each amount is. "Base salary: $X" and "$X base" count for it. "Bonus of $X", "$X signing bonus", "OTE" (on-target earnings: base plus commission) and "commission" count against it. "$X plus equity" is still base pay. When several ranges tie, one per level or per city, the answer runs from the lowest to the highest. For the workplace it reads "hybrid" or "remote" in the location line first. In the text, "not a hybrid role" means on-site; "hybrid" or "two days a week in the office" means hybrid; "not remote" means on-site; "fully remote" or "remote within the US" means remote; "on-site", "in-office" or "5 days a week" means on-site. "In-person" and "in the office" don't count by themselves, because they turn up in culture and perks text ("collaborating in-person", "for those in the office: lunch"). Anything else is "unknown".
- `model.py` sends the same text to a model running on the laptop through [Ollama](https://ollama.com), with a JSON schema so the answer always has the four fields, and the temperature at 0. The two models are NVIDIA's Nemotron 3 Nano and Qwen3 4B Instruct, both with 4 billion parameters at 4 bits (Q4_K_M).
- `evaluate.py` scores each method. A pay answer is right when both numbers are within 0.5% of what the employer entered and the period matches. A workplace answer is right when it's the same choice. "Unknown" counts as wrong, and the table also shows how often each method was right when it did answer. "Rules, then a model" keeps the rules' answer and asks the model only where the rules found nothing.

Both methods see the same thing: the title, the location line and the text. Past 12,000 characters they see the first and last 6,000, because pay is often near the end.

My run kept 41,332 postings from 1,020 job boards. Of the 25,579 in the US, 13,773 had a pay range in US dollars in the hiring system, but only 2,416 of those state both numbers in their text, by the year or the hour. Another 3,324 have a dollar sign in the text without both numbers. So for postings on these two systems, the hiring system's own pay field is the better source, and a parser like this is for postings that only come as text.

## Run it

```
pip install -r requirements.txt
python -m pytest -q
python rules.py examples/posting.txt
python model.py examples/posting.txt              # needs Ollama and: ollama pull nemotron-3-nano:4b
python fetch.py examples/boards.txt               # one board per line: "ashby <board name>" or "lever <board name>"
python prepare.py                                 # add --quick for 10 postings per test
python evaluate.py --set dev                      # also needs: ollama pull qwen3:4b-instruct-2507-q4_K_M
python plot.py
```

`examples/boards.txt` holds Ashby's own job board, which lands in the building set, so the steps run end to end in a few minutes. `evaluate.py` keeps every model answer in `../data/answers.jsonl`, so a second run only asks for what is missing. `plot.py` draws `parser.png` from `results.json`, the full test.

## Data and license

The postings belong to the employers who wrote them, so this folder holds no posting text, no list of jobs and no list of boards beyond Ashby's own: only the code, the counts and the scores. The example posting is made up. Ashby's and Lever's documentation describe these feeds as public; neither asks for a key.

## Limits

- The answer key is what each employer entered, and a few entries don't match their own text: one posting picked on-site in the field and says "Hybrid in San Francisco" in the text. Those count against every method.
- The pay test only has postings whose text states both of the employer's numbers. It measures reading pay that is there, not noticing that a posting has none.
- Ashby and Lever are used mostly by tech companies and startups, so these postings lean toward software, sales and operations jobs. A hospital or a university writes its postings differently.
- "Hybrid" in a product name ("hybrid power systems") reads as a hybrid job, and a sales posting can state its deal sizes the way others state pay.
- One prompt, two small models at temperature 0, and no worked examples in the prompt. A bigger model, or a few examples, might do better on the workplace.
- With 200 postings for each question, a gap of a point or two between methods is within chance.
