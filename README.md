# winter-ai-30

One small project a day, December 22, 2026 to January 10, 2027. Each one is a part of HireSignal, a tool that will read a job posting and return a fit score, what is known about sponsorship, and the resume lines that match.

Every model gets compared with something simpler, on filings it has never seen. Public or synthetic data only.

| Day | Question | Answer |
|---|---|---|
| Dec 22 | [Can a model tell the kind of work from a job title?](day01-lca-baseline/README.md) | 81.2% right, against 76.5% for looking up the exact title. On titles it has never seen, 71.6% against 51.2%. |
| Dec 23 | [Would more data help?](day02-learning-curves/README.md) | A little. Adding the employer's name gained 1.5 points. Adding half again as many filings gained 0.3. |
| Dec 24 | [Does a hidden layer help?](day03-numpy-net/README.md) | About half a point, for ten times the weights. |
| Dec 26 | [Does attention help?](day04-self-attention/README.md) | Barely: 81.1%, against 81.0% for averaging the words. |
| Dec 27 | A mini GPT on public job descriptions | Next |

The neural net and the attention layer are written in numpy, with tests that check the backpropagation against measured slopes.

## Data

The filings are the Labor Department's [H-1B disclosure files](https://www.dol.gov/agencies/eta/foreign-labor/performance) for April to September 2026. They're too big for this repo. Each day's README says which files it needs and how to run it.
