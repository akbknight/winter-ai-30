# Day 3: does a hidden layer help?

Days 1 and 2 used logistic regression, which adds up a score for each word in a job title. A neural net with a hidden layer can also learn combinations of words. This builds a small one in numpy, gives it the same inputs and compares the two.

June 2026 picked the settings, with training on April and May. Then every model trained on April to June (226,600 filings) and was tested on July to September (115,452 filings, 28,609 of them with a title that never appears in training).

![Accuracy of both models, with and without the employer name](hidden_layer.png)

| | Title only | Title only, new titles | Title + employer | Title + employer, new titles |
|---|---|---|---|---|
| Logistic regression | 81.2% | 71.6% | 83.1% | 73.6% |
| Neural net, average of 3 runs | 81.8% | 72.4% | 83.7% | 74.0% |

## What it shows

- The hidden layer added about half a point, or roughly 590 more filings right out of 115,452. The net won in all three runs, with and without the employer name.
- The employer name added 1.9 points to either model.
- The net has 5.2 million weights for the title-only version. Logistic regression has about 488,000.
- New titles are still the weak spot. The best model gets 74.0% of them.

HireSignal can start with logistic regression and the employer name. It gets 83.1% and is much smaller.

## How the net works

1. A title becomes a row of 40,692 numbers, one per word or letter group. Almost all of them are zero.
2. The hidden layer turns that row into 128 numbers. Any that come out negative are set to zero (ReLU).
3. The output layer turns those into 12 scores, one per occupation group, and softmax turns the scores into probabilities.
4. Backpropagation works out how much each weight added to the error, and Adam moves each weight a small step the other way.

`test_net.py` checks step 4. It nudges every weight up and down, measures how the error changes, and compares that with what backpropagation says.

## Limits

- I tried 10 settings. More units or more training could do better.
- With no hidden layer, this code got 81.0% on June and scikit-learn's logistic regression got 82.2%. So the table compares the net with scikit-learn, the stronger of the two.
- Switching off half the hidden units at random during training (dropout) helped on new titles in June: 73.4% against 72.6%. That was one run of each.
- Day 1 tested its model on the same July to September file.
- Employers choose the code, so part of what the employer name teaches is each employer's filing habits.

## Run it

Needs the day 1 and day 2 folders and the data next to this one.

```
pip install -r requirements.txt
python -m pytest -q
python train.py ../data
python plot.py
```

Training and testing take about 4 minutes on a laptop CPU. All numbers are in `results.json`.
