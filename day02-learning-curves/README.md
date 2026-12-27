# Day 2: would more data help?

Day 1 guessed an occupation group from a job title and got 81.2% right. This checks what would raise that: more filings, or something besides the title.

I trained the same model on 1,000 to 153,949 filings from April and May 2026 and checked it on 72,651 filings from June. Then I did it again with the employer's name added. The July to September file from day 1 was not opened, so it is still clean for a final test.

![Accuracy by training size, with and without the employer name](learning_curve.png)

| Filings used | Title only | Title + employer | June filings whose title was already seen |
|---|---|---|---|
| 1,000 | 75.5% | 75.5% | 37% |
| 3,000 | 78.3% | 78.5% | 48% |
| 10,000 | 79.9% | 80.5% | 59% |
| 30,000 | 80.9% | 81.9% | 67% |
| 100,000 | 81.8% | 83.2% | 74% |
| 153,949 | 82.1% | 83.8% | 76% |

## What it shows

- More filings help mostly because more titles have been seen. On titles the model has seen, it gets about 85% whether it trained on 3,000 filings or 153,949.
- On new titles it moved from 70.4% to 72.8% while the data grew 154 times.
- Common titles have a limit. For titles with at least 20 June filings, a rule that sees only the title could get 87.6% at best, because employers file the same title under different codes. The title-only model gets 87.1%.
- The employer name gets past that limit: 89.1% on the same filings.
- At 100,000 filings, adding the employer name gained 1.5 points. Adding the other 53,949 filings without it gained 0.3.

So HireSignal should use the employer name, which every job posting has. New titles are still the weak spot.

## Limits

- The 87.6% limit uses June's own labels, so a real rule would land a little lower.
- Employers choose the code. Part of what the employer name teaches the model is each employer's filing habits.
- Each point up to 100,000 is the average of three random samples. The gap between the best and worst sample was 1.0 point at 3,000 filings and 0.1 at 100,000.

## Run it

Needs the day 1 folder and its data next to this one.

```
pip install -r requirements.txt
python -m pytest -q
python curves.py ../data
python plot.py
```

About 80 seconds on a laptop CPU. All numbers are in `results.json`.
