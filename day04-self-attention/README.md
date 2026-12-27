# Day 4: self-attention from scratch

Attention is the step in GPT-style models where words look at each other and each one takes something from the rest. A GPT only lets a word look back at the ones before it. Here it sees the whole title. This builds one attention layer in numpy, including the backpropagation, and checks whether it helps guess the occupation group from a job title.

Three nets get the same words. The first averages the word vectors, so it can't see their order. The second lets the words look at each other first, but it isn't told the order either. The third also gets each word's place in the title.

June 2026 picked the settings, with training on April and May. Then every net trained on April to June (226,600 filings) and was tested on July to September (115,452 filings, 28,609 of them with a title that never appears in training).

![Accuracy on the titles as written and read backwards](word_order.png)

| | Title only | Title only, new titles | Title + employer | Title + employer, new titles |
|---|---|---|---|---|
| Average of the words | 81.0% | 71.6% | 82.9% | 72.8% |
| Attention, word order hidden | 81.0% | 71.2% | 82.9% | 72.4% |
| Attention | 81.1% | 71.1% | 83.1% | 72.7% |
| Day 3's net | 81.8% | 72.4% | 83.7% | 74.0% |
| Logistic regression | 81.2% | 71.6% | 83.1% | 73.6% |

The nets are the average of three runs.

## What it shows

- Attention added 0.1 points over averaging, about 160 more filings right out of 115,452. It was ahead in all three runs, with and without the employer's name.
- All of the gain came from titles it had seen in training. On new titles it lost half a point.
- It did learn the word order. When it reads the titles backwards, 8% of its answers change and it falls to 79.3%. The other two don't change at all.
- The order says little in this data. In the training filings, 196 sets of words were filed in more than one order, like "software engineer" and "engineer software" (counting orders with at least 5 filings). The order changes the usual group for 39 of them, and those are 1.2% of the filings.
- Day 3's net is still the best. It also gets pairs of neighboring words, and it has 5.2 million weights against 1.4 million here.

HireSignal keeps logistic regression and the employer name, as on day 3. The next project is a small GPT, which uses the same layer with one change: words can only look back.

## Where the words look

![Where each word looks in two titles](attention.png)

These are the two titles where attention gained and lost the most filings against averaging. "Other" is every occupation outside the 11 groups from day 1.

In "project - software engineer iii", head 1 has every word looking mostly at "project", and the net gets the title wrong. In the training filings, 1,236 of the 1,371 with both "project" and "engineer" in the title are in Other. Take "project" out and the net says Software.

The picture shows where the words look. It doesn't prove why the net answered as it did, so `look.py` also tries both titles with each word left out.

In the most filed title, "software engineer", the word "engineer" puts 77% to 98% of its look on "software", depending on the head.

## How attention works

1. Each word becomes 64 numbers, built from the word itself, its letter groups and its place in the title.
2. From those, the net makes a query (what the word is looking for), a key (what it has) and a value (what it passes on).
3. It compares every query with every key. Softmax turns the scores into shares that add up to 100%.
4. Each word adds up the values by those shares and adds the result to its own 64 numbers. Four heads do this side by side, each with 16 of the numbers.
5. The word vectors are averaged, and one hidden layer and softmax turn that into a guess.

`test_attention.py` nudges every weight to check the backpropagation, compares the layer with the formula done one word at a time, and checks that padding a short title changes nothing. It also trains on "dog bites man" and "man bites dog". Averaging gets half of them right, and attention gets them all once it knows the order.

## Limits

- I tried 16 settings for each net. The best ones used the longest training, so more could help.
- This is one attention layer. GPT-style models stack many.
- 67% of the test titles have three words or fewer. Longer ones didn't show a clear gain either: 0.6 points up with five words, and 0.3 down with six or more.
- Attention led by 0.4 points on June and by 0.1 on July to September.
- It took about twice as long to train as averaging.
- Days 1 and 3 used the same July to September file for testing.

## Run it

Needs the day 1 folder and the data next to this one.

```
pip install -r requirements.txt
python -m pytest -q
python train.py ../data
python look.py ../data
python plot.py
```

Training and testing take about 10 minutes on a laptop CPU. The scores are in `results.json`, and `look.py` prints the rest.
