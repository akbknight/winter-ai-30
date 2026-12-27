# Day 1: guess the occupation from a job title

Employers file a Labor Condition Application (LCA) before an H-1B petition. Each filing has a job title and a government occupation code. This model reads the title and picks one of 12 occupation groups. HireSignal needs that step to connect a job posting to past filings for the same kind of work.

I first planned to predict denials. In the April to June file, 0.7% of filings were denied, so a model that always says "not denied" is 99.3% accurate and tells you nothing.

## Data

U.S. Department of Labor, [LCA disclosure data](https://www.dol.gov/agencies/eta/foreign-labor/performance), fiscal year 2026. H-1B rows only.

- Train: Q3, decided April to June 2026, 226,600 filings
- Test: Q4, decided July to September 2026, 115,452 filings

The setting was chosen inside Q3 (fit on April and May, checked on June). Q4 was not used for any choice.

## Result on Q4

| Method | All filings | Titles seen in Q3 | New titles |
|---|---|---|---|
| Always guess the most common group | 42.2% | 39.2% | 51.2% |
| Look up the exact title | 76.5% | 84.9% | 51.2% |
| TF-IDF + logistic regression | 81.2% | 84.4% | 71.6% |

These are accuracy figures. Macro F1, which counts every group equally, is 0.60 for the model and 0.53 for the lookup.

For a title that was already in the training data, the lookup is slightly better than the model. The model helps on the 28,609 filings (25%) with a title it had not seen.

## Weak spots

- Operations research (F1 0.37) and management analyst (0.43) are the worst groups. BI analyst is 0.51.
- "Business Analyst" splits three ways: BI analyst 35%, management analyst 22%, systems analyst 19%. Employers file the same title under different codes, so the title alone cannot settle it.
- The label is the code the employer chose. It can be wrong.
- An LCA is not a visa approval or a promise to sponsor. One filing can also cover several workers.

## Run it

Download the Q3 and Q4 files from the page above into `../data` as `LCA_FY2026_Q3.xlsx` and `LCA_FY2026_Q4.xlsx`. They are about 200 MB together and are not in this repo.

```
pip install -r requirements.txt
python prepare.py ../data
python -m pytest -q
python train.py ../data
python predict.py ../data "Business Intelligence Analyst"
```

Training takes about 90 seconds on a laptop CPU. All scores are in `results.json`.

## Next

- Learning curves: does more data help, or is the title the limit?
- Use the lookup for known titles and the model for new ones, checked on June before touching Q4.
