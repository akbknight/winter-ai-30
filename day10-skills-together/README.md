# Day 10: which skills show up together in job postings

In 8,492 U.S. job postings for analyst, analytics and data roles, Excel (33%) and SQL (32%) are the skills asked for most, and skills come in groups: 81% of the postings that ask for Python also ask for SQL, and 65% of those that ask for Power BI do too. A posting's other skills point to the one it's missing: the 100 most similar postings put it in their top 3 guesses 49% of the time, against 29% for guessing the most common skills.

![Which skills come with which, and how well each method guesses a hidden skill](skills.png)

| Most asked for | Postings | Share |
|---|---|---|
| Excel | 2,812 | 33% |
| SQL | 2,719 | 32% |
| Dashboards | 1,985 | 23% |
| Python | 1,826 | 22% |
| Statistics | 1,667 | 20% |
| Process improvement | 1,573 | 19% |
| Project management | 1,426 | 17% |
| Microsoft Office | 1,424 | 17% |
| Power BI | 1,368 | 16% |
| Forecasting | 1,341 | 16% |
| Requirements | 1,335 | 16% |
| Supply chain | 1,252 | 15% |
| Tableau | 1,201 | 14% |

| A posting that asks for | Also asks for |
|---|---|
| Python | SQL 81%, statistics 55%, dashboards 38% |
| Statistics | SQL 67%, Python 60%, dashboards 38% |
| Power BI | SQL 65%, dashboards 62%, Excel 60% |
| Dashboards | SQL 59%, Excel 45%, Power BI 42% |
| SQL | Python 55%, dashboards 43%, statistics 41% |
| Forecasting | Excel 53%, SQL 49%, dashboards 43% |
| Excel | SQL 37%, PowerPoint 33%, dashboards 32% |

Some pairs show up together far more often than their own shares would give by chance (pairs where each skill, and the pair, are in at least 30 postings):

| Pair | Postings with both | Times as often as chance |
|---|---|---|
| Power Apps and Power Automate | 53 | 47.8 |
| Google Analytics and Adobe Analytics | 32 | 33.1 |
| Spark and Hadoop | 38 | 25.7 |
| SAS and SPSS | 62 | 23.5 |
| Jira and Confluence | 118 | 22.4 |
| SAS and Stata | 49 | 19.6 |
| Snowflake and dbt | 77 | 14.2 |
| Azure and Google Cloud | 32 | 13.4 |

| Guessing a hidden skill, 7,113 guesses | First guess right | In the top 3 |
|---|---|---|
| Most common skills (the simple method) | 11.8% | 29.4% |
| Skills seen together | 22.9% | 40.9% |
| Most similar postings | 28.7% | 48.8% |

The test hides each skill of each posting in turn and guesses it from the others, on 1,236 postings from 357 employers. No posting from those employers was used to make the guesses. Every number here comes from `results.json`, with shares rounded to whole percents.

## What it means for a resume

Of the postings that ask for Python, 81% also ask for SQL. Of those that ask for Power BI, 65% ask for SQL and 60% for Excel. So if you have both halves of a pair, show both. For HireSignal, the counts can point the fit check to skills that often come with the ones a posting names, so it can look for them in the rest of the posting.

## How it works

- `skills.json` lists 64 skills and the ways postings write them, matched as whole words. A few need care: "excel at" isn't Excel, "R&D" and "A/R" aren't R, "regression testing" isn't regression, "DBT" in a health posting isn't dbt, and "a culture of experimentation" isn't A/B testing. A skill in the employer's own name (Salesforce at Salesforce) doesn't count for that employer's postings. `test_skills.py` checks these.
- `skills.py` keeps U.S. postings with a description of at least 500 characters, counts each job once (many employers post one job in several cities), and finds the skills in its title and text. Then it counts how often each skill shows up and how often two show up together, and runs the test.
- The test sends one employer in five to the test side, by a hash of the name, so no employer is on both sides. Three ways to guess: the most common skills (the simple method), the skills that most often come with the ones the posting shows, and a vote of the 100 training postings whose skills overlap most with it.
- `plot.py` draws the chart.

## Run it

```
pip install -r requirements.txt
python -m pytest -q
python skills.py --jsonl examples/postings.jsonl --out example-results.json
python skills.py --db path/to/jobs.sqlite        # the job scanner's database, not in this repo
python plot.py
```

`examples/postings.jsonl` holds 8 made-up postings, so the steps run anywhere. A file of your own postings works the same way, one `{"employer", "title", "us", "description"}` per line, with `"us": 1` for U.S. postings. The results here came from a job scanner's database: postings it read from employers' public job boards between December 23 and 30, 2026. The scanner keeps analyst-type titles (analyst, analytics, business intelligence, data scientist and the like) and early-career programs; 5,555 of the 8,492 postings have "analyst" in the title.

## Data and license

The postings belong to the employers who wrote them, so this folder holds no posting text and no list of employers or boards: only the code, the skill list and the counts. Greenhouse, Lever and Ashby document their job board feeds as public ([Greenhouse](https://docs.greenhouse.io/job-board.html), [Lever](https://github.com/lever/postings-api), [Ashby](https://developers.ashbyhq.com/docs/public-job-posting-api)), and the rest come from employers' own public career sites. The example postings are made up.

## Limits

- One week of postings from the boards one job scanner reads, for the titles it keeps. Another list of employers, other roles or another month would give other shares.
- A word list finds a skill only when a posting names it in one of the listed ways.
- Some words mean something else in context: "statistics" is often a degree field ("a degree in math, statistics or economics"), and "supply chain" or "process improvement" can come from the company's description, not the job.
- A skill counts once per posting, whether it's required or a plus.
- The same job posted with different text counts twice.
- A skill in the employer's name is never counted for that employer, so a real mention can be missed.
- The test measures how predictable skill lists are. It says nothing about what a hiring manager will accept.
