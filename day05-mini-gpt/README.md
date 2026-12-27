# Day 5: a mini GPT on public job descriptions

This trains a small GPT from scratch on the Labor Department's descriptions of 751 occupations, then asks it about 77 it has never seen. Shown one line and ten jobs, it picks the right job 62.4% of the time. Counting the words in common gets 64.4%, and the two together get 74.9%.

![How often each method picks the right job out of ten](which_job.png)

| | Next piece right | Bits per letter | Right job out of ten |
|---|---|---|---|
| Guessing | | | 10% |
| Counting what comes next | 37.2% | 1.324 | 12.4% |
| The small GPT | 38.6% | 1.302 | 62.4% |
| Words in common | | | 64.4% |
| The small GPT + words in common | | | 74.9% |
| A ready-made model | | | 78.2% |
| A ready-made model + words in common | | | 80.2% |

The GPT rows are the average of three runs.

**Next piece:** the net reads a job's title and summary, then guesses its tasks one piece at a time. A piece is a word or part of one. Bits per letter say how surprised it was by the real text, so lower is better.

**Right job:** it gets one task and ten jobs, and picks the job that makes the task most likely.

The simple methods:

- Counting what comes next looks at the last six pieces and at what followed them in training.
- Words in common compares the task with each job's title and summary. Rare words count for more.
- The ready-made model is Qwen3 Embedding 0.6B, which runs on the same laptop. It has 596 million weights, against 3.7 million here, and I didn't train it.

## What it shows

- The GPT beat counting at the next piece in all three runs, by 1.1 to 1.7 points.
- Most pieces are easy to guess without knowing the job. With the title and summary taken away, the GPT still gets 35.9%.
- Counting only sees six pieces back, so it hardly knows which job it's reading about. The GPT can look back far enough to read the title and summary.
- The GPT and the shared words get different lines wrong. That's why they gain 10 points together.
- The ready-made model beats both. HireSignal will use it, with the shared words, to match resume lines to a job posting.

On day 4, word order hardly mattered in job titles, and I expected it to count for more in full sentences. It still counts for little. I cut 1,226 tasks in half and let the GPT guess the second half:

| The first half | Next piece right | Bits per letter |
|---|---|---|
| As written | 39.0% | 1.347 |
| With its words shuffled | 38.5% | 1.363 |
| Gone | 35.1% | 1.503 |

The words give most of the help. Their order adds about a tenth of it, going by the bits. The word right before the cut stayed in place each time.

## What it writes

This is the first line it wrote for three test jobs. I picked the jobs before it had written anything.

| Job | Line |
|---|---|
| Budget Analysts | Review the accuracy of current and statistical findings to determine amount and accuracy of sales, using computer software. |
| Web Developers | Test software to ensure proper well as it is operating properly. |
| Bicycle Repairers | Locate and mark patterns on bending materials. |

They sound like job descriptions and often miss the job. The ready-made model matched 52% of the GPT's lines to the job they were written for, against 78% for real ones.

It copies a little. 3.6% of its lines stand word for word in the training text.

## How a GPT works

1. A tokenizer cuts the text into pieces. It starts with single letters and keeps merging the pair that turns up most, until there are 2,000 pieces.
2. Each piece becomes 256 numbers. Its place in the text is added to them.
3. Four layers follow. In each one, every piece looks at the ones before it and takes something from them. That's the attention from day 4, except that it can't look ahead. Then a small net works on each piece by itself.
4. The numbers that come out are compared with all 2,000 pieces, and softmax turns that into a chance for each one to come next.
5. Training changes the 3.7 million weights so that the piece that really came next gets a better chance. To write, it draws a piece by those chances, adds it to the text and starts again.

PyTorch works out the backpropagation here. Days 3 and 4 did it by hand.

`test_gpt.py` changes a later piece and checks that nothing before it moves. It compares the attention with the formula worked out one piece at a time, and checks that the counting method's chances add up to one. It also has a tiny GPT learn one text by heart.

## Limits

- The nine wrong jobs are picked at random, so many are easy to rule out. Against similar jobs, every method would do worse.
- O*NET tasks are all written in the same style. Resumes and real postings are messier.
- 1.5 million letters is very little to learn from. A net with three times the weights did worse on the jobs I used to pick the settings.
- I tried five settings for the GPT. More could help.
- The ready-made model may have read O*NET when it was trained. The GPT never saw the test jobs, though 1.6% of their tasks share eight or more words in a row with a training text.

## Run it

```
pip install -r requirements.txt
python -m pytest -q
curl --create-dirs -o ../data/onet/task_statements.csv https://www.onetcenter.org/dl_files/database/db_31_1_csv/task_statements.csv
curl --create-dirs -o ../data/onet/occupation_data.csv https://www.onetcenter.org/dl_files/database/db_31_1_csv/occupation_data.csv
python train.py ../data/onet
python match.py ../data/onet
python probe.py ../data/onet
python plot.py
```

Training takes about 35 minutes on a laptop graphics card with 8 GB. Without one, `python train.py ../data/onet --quick` trains a tiny net in about five minutes, which only shows that the code works. On Windows, pip installs PyTorch without graphics card support, and [pytorch.org](https://pytorch.org/get-started/locally/) has the command for the other version.

For the ready-made model, install [Ollama](https://ollama.com), run `ollama pull qwen3-embedding:0.6b` and add `--ready` to `match.py` and `probe.py`.

The scores are in `results.json`, `match.json` and `probe.json`. The trained nets aren't in the repo.

## Data

This page includes information from the [O*NET 31.1 Database](https://www.onetcenter.org/database.html) by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. O*NET® is a trademark of USDOL/ETA. Akshay Kumar has modified all or some of this information. USDOL/ETA has not approved, endorsed, or tested these modifications.
