# winter-ai-30

One small project a day, December 22, 2026 to January 10, 2027. Each one is a part of HireSignal, a tool that will read a job posting and return a fit score, what is known about sponsorship, and the resume lines that match.

Every model gets compared with something simpler, on filings or jobs it has never seen. Public or synthetic data only.

| Day | Question | Answer |
|---|---|---|
| Dec 22 | [Can a model tell the kind of work from a job title?](day01-lca-baseline/README.md) | 81.2% right, against 76.5% for looking up the exact title. On titles it has never seen, 71.6% against 51.2%. |
| Dec 23 | [Would more data help?](day02-learning-curves/README.md) | A little. Adding the employer's name gained 1.5 points. Adding half again as many filings gained 0.3. |
| Dec 24 | [Does a hidden layer help?](day03-numpy-net/README.md) | About half a point, for ten times the weights. |
| Dec 26 | [Does attention help?](day04-self-attention/README.md) | Barely: 81.1%, against 81.0% for averaging the words. |
| Dec 27 | [Can a small GPT tell which job a line comes from?](day05-mini-gpt/README.md) | 62.4% right out of ten jobs, against 64.4% for counting shared words. Together they get 74.9%. |
| Dec 28 | [Do 8 experts help a small GPT?](day06-mixture-of-experts/README.md) | A little: 4% better at predicting filings for the same work. A random table beat the learned router, and counting words still named the occupation best. |
| Dec 29 | [Can rules read the pay and the workplace from a posting as well as a small model?](day07-posting-parser/README.md) | For pay, about: 87.0% exactly right, against 87.5% and 88.0% for two models on a laptop, and 89.5% together. For remote, hybrid or on-site, Nemotron won, 70.5% against 39.5%. |
| Dec 30 | [Can a small model read what a posting says about visa sponsorship?](day08-sponsorship-line/README.md) | Yes: Qwen got 92.5% right on 200 new postings and was never wrong when it said no or yes. A phrase list got 90.5%. Of 62,765 postings, 27% say no, and most of those ask for citizenship or a clearance without mentioning sponsorship or a visa. |
| Dec 31 | [Can a small model rewrite resume bullets for a job without making things up?](day09-bullet-truth-check/README.md) | Not when asked the usual way: 92 of 100 rewrites made something up. A checker caught 86 of the 93, and leaving the bullet alone did best |
| Jan 1 | [Which skills show up together in job postings?](day10-skills-together/README.md) | Excel (33%) and SQL (32%) lead 8,492 U.S. analyst-type postings, and skills come in groups: 81% of the postings that ask for Python also ask for SQL. The most similar postings guess a hidden skill in 3 tries 49% of the time, against 29% for the most common skills |
| Jan 2 | Answers from a folder of notes, with the source shown | Next |

The neural net and the attention layer are written in numpy, with tests that check the backpropagation against measured slopes. The GPT and the mixture of experts use PyTorch. The posting parser is regular expressions, tested against two models run through Ollama.

## Data

The filings are the Labor Department's [H-1B disclosure files](https://www.dol.gov/agencies/eta/foreign-labor/performance) for April to September 2026. They're too big for this repo. Day 5 uses the Labor Department's [O*NET 31.1 Database](https://www.onetcenter.org/database.html) of job descriptions, under the CC BY 4.0 license. Day 7 reads the public job feeds of [Ashby](https://developers.ashbyhq.com/docs/public-job-posting-api) and [Lever](https://github.com/lever/postings-api); the postings belong to the employers, so only counts and scores are kept here. Each day's README says which files it needs and how to run it.
