# Day 6: a mixture of experts on job filings

This trains four small GPTs on 183,220 H-1B job filings from the spring and tests them on 101,400 from the summer. Splitting the net inside each layer into 8 experts, with a router that picks 2 for each piece, cut the bits per filing by 4% for the same work per piece. A fixed random table in place of the router did better, and counting words still named the occupation more often than any of the nets.

| | Weights | Weights at work on each piece | Bits per filing | Occupation right | Pay off by |
|---|---|---|---|---|---|
| Looking up the same title (and employer) | | | | 60.6% | 12.2% |
| Word counts | 40.4 million | | | 68.6% | 10.8% |
| Small GPT | 1.06 million | 1.06 million | 51.02 | 65.4% | 10.8% |
| Big GPT, net 4x as wide | 2.64 million | 2.64 million | 49.48 | 65.7% | 10.5% |
| 8 experts, a router picks 2 | 2.65 million | 1.07 million | 48.99 | 66.5% | 10.4% |
| 8 experts, a fixed random table picks 2 | 2.64 million | 1.06 million | 48.17 | 66.9% | 10.5% |

The GPT rows are the average of three runs, which were never more than 0.2 bits apart.

**A filing** is one line of text: the job title, the employer, the city, the standard occupation the employer picked on the form, and the yearly pay as one of 48 steps 5% apart, starting at $40,000. For example (made up): `senior data analyst | example health, inc. | dallas, tx | data scientists | $96,265`.

**Bits per filing:** a net reads a filing one piece at a time and gives a chance to every piece that could come next. A piece is a word or part of one, and the pay is one piece. The bits add up how surprised the net was by each real piece, so lower is better.

**Occupation right:** given the title, employer and city, the net writes exactly the right occupation, piece by piece.

**Pay off by:** the middle of the pay steps the net thinks likely, against the real pay, as a median over all filings.

The simple methods:

- Looking up finds the most common occupation for the same title and employer in the spring, then for the same title, then the most common one of all. For pay it takes the median of the closest match it can find, from the same title, employer and city down to the same occupation.
- Word counts give one weight to each word of the title and the employer, each pair of words in the title, the whole title, the whole employer, the city and the state, for each possible answer, and add them up. For the pay they also read the occupation, as the nets do by then.

## What it shows

- The experts helped, and the router wasn't why. For the same work per piece they beat the small GPT by 2 bits per filing. They also beat the big GPT by half a bit, and it does 2.5 times their work. The random table did better still, with 48.17. So here the gain came from the extra weights, and the router's learned choice of experts did worse than a random one.
- Word counts named the occupation more often: 68.6%, against 66.9% for the best net. The bigger nets were a little better at the pay, 10.4% to 10.5% off, against 10.8% for word counts and the small GPT.
- The experts were also the slowest to train. They did 40% of the big GPT's work per piece and still took the longest, 306 seconds, against 253 for the random table, 215 for the big GPT and 144 for the small one. At this size, on one laptop graphics card, sorting the pieces to their experts costs more time than the smaller nets save.

Filings by an employer the nets never saw are the harder test. There are 13,734 of them, 13.5% of the summer:

| | Bits per filing | Occupation right | Pay off by |
|---|---|---|---|
| Looking up the same title (and employer) | | 50.7% | 17.1% |
| Word counts | | 60.9% | 14.8% |
| Small GPT | 91.51 | 58.7% | 14.5% |
| Big GPT, net 4x as wide | 92.89 | 58.5% | 14.5% |
| 8 experts, a router picks 2 | 94.70 | 59.4% | 14.6% |
| 8 experts, a fixed random table picks 2 | 88.02 | 61.4% | 14.2% |

Here the router did worst of the four nets at bits, and the random table did best on all three measures. It even named the occupation more often than word counts, 61.4% against 60.9%. My guess is that the router fit the employers it knew more closely, so a new name surprised it more.

For HireSignal this changes nothing. Word counts named the occupation best overall, the best net was only half a point ahead of them on new employers, and word counts are far simpler to run.

## What the experts do

![How often you can name a piece's expert from a clue](name_it.png)

I took 20,000 summer filings and wrote down which expert counted most for each piece. Then I learned from the first half of them which expert usually goes with each clue, and tried that on the second half.

- Knowing the piece itself, you can name its expert 79.4% of the time in the first layer and 59.4% in the last. Knowing the filing's occupation, 19.3% and 19.4%, against 16.2% and 16.6% knowing nothing. The word decides the expert far more than the job does.
- The [Mixtral paper](https://arxiv.org/abs/2401.04088) found the same in a far bigger model: no clear pattern by topic, more by the kind of word.
- That may be why the random table did so well. The router mostly picks experts by the piece, above all in the first layer, and the table does only that: it sends a piece to the same two experts every time.

![Which expert works on which part of a filing](experts.png)

The second picture counts, for each part of a filing, the pieces the net reads while it guesses that part.

- Each part leans toward a few experts. Past the first layer, the busiest expert for the title, employer, city or occupation gets 37 to 77 of every 100 pieces read while guessing it, where an even split would give 25.
- The pay goes furthest. In every layer of every run, one expert gets the piece read before the pay in 88 to 100 of every 100 filings. That piece is always the mark that ends the occupation, so this is the router going by the piece again.
- Some experts have clear favorites, which they get nearly every time those pieces come up. In the first run, one in the first layer gets "senior", "lead", "sr", "associate" and "manager". In the third run, one in the first layer gets "seattle", "sunnyvale", "bellevue" and "houston", and one in the second layer gets "deloitte", "ernst", "young" and "consulting". `python look.py ../data` prints the favorites of every expert.
- Sending one expert home and letting the next best one step in costs the most in the first layer: 16.1 to 28.5 bits per filing at worst, depending on the run. In the last layer it's never more than 2.9.

## How a mixture of experts works

1. Each layer of a GPT has attention, then a small net that works on each piece by itself. Here that net is 8 experts, each half as wide as the small GPT's net. The big GPT's net is four times as wide.
2. A router, one more small layer, grades every expert for the piece. The 2 with the best grades work on it, and their answers are added, weighted by their grades. Two half-width experts do as much work as the small GPT's net.
3. The other 6 do nothing for that piece. So the GPT can hold many weights while each piece uses only some of them.
4. Training can end up sending most pieces to a few experts. A penalty from the [Switch Transformer paper](https://arxiv.org/abs/2101.03961), with the paper's weight of 0.01, grows when the work is uneven. It's 1 when the work is even. Here it went as high as 1.09 during training and ended between 1.00 and 1.02.
5. The random table follows the [Hash Layers paper](https://arxiv.org/abs/2106.04426), which sends each piece to experts from a fixed random list instead of a router. Here each layer has its own list, made once, naming 2 experts for every piece, and both count the same.

The graphics card runs all the experts at once: the pieces are sorted by expert, packed into one box, multiplied and put back.

`test_experts.py` has 26 tests. It checks the experts against the formula worked out one piece at a time, that only the picked experts work and nobody works on padding, and that the penalty is about 1 when the work is shared and 4 when the same 2 experts out of 8 do everything. It also checks that a piece can't see the ones after it, that the grading matches working it out by hand, and that a tiny net can learn a few filings by heart.

## Limits

- One size of net, one learning rate, two dropout values and 3,000 training steps of 1,024 filings for every kind, and the penalty's weight wasn't tuned. The experts did best on the check filings at step 2,500, so they had started to fit the spring too closely, and other settings could change the order.
- The nets write the occupation piece by piece and could write one that doesn't exist. Word counts pick one of the 570 real ones.
- The nets and word counts guess the pay in steps 5% apart, so up to 2.5% of their miss can be rounding. The lookup's median isn't rounded.
- 28.1% of the summer filings have a title, employer and city that came up in the spring, and 73.8% have a title that did. Memory counts for a lot, which is why the table for new employers is there.
- Training times are from one laptop graphics card and include short pauses to let it cool.
- A filing is an employer's statement to the Labor Department about a job for a visa worker. It doesn't show whether anyone got the visa or the job. One filing can cover several workers, and jobs that didn't need a visa aren't in here.

## Run it

Download the Q3 and Q4 files from the Labor Department's [disclosure data page](https://www.dol.gov/agencies/eta/foreign-labor/performance) into `../data` as `LCA_FY2026_Q3.xlsx` and `LCA_FY2026_Q4.xlsx`. They are about 200 MB together and aren't in this repo. This folder uses `gpt.py` and `jobs.py` from `../day05-mini-gpt`, so keep the two side by side.

```
pip install -r requirements.txt
python -m pytest -q
python prepare.py ../data
python train.py ../data
python words.py ../data
python look.py ../data
python table.py
python plot.py
```

`train.py` takes about 80 minutes on a laptop graphics card with 8 GB, `words.py` about 11 minutes without one, and `look.py` about 3. `python train.py ../data --quick` and then `python look.py ../data --quick` train and open tiny nets in about 3 minutes on the processor, which only shows that the code works. On Windows, pip installs PyTorch without graphics card support, and [pytorch.org](https://pytorch.org/get-started/locally/) has the command for the other version.

The scores are in `results.json`, `words.json` and `look.json`, and `table.py` prints every result on this page. The trained nets aren't in the repo.

## Data

The filings are the U.S. Department of Labor's Labor Condition Application disclosure data for fiscal year 2026, quarters 3 and 4 (April to September 2026). I kept certified, full-time H-1B filings with a job title and an occupation, and dropped the 22 whose pay came to more than 20 times the local wage. Every one of those would pay over $3 million a year, so they look like typing mistakes. All the methods learn from filings decided April 1 to June 21, settings are picked on June 22 to 30, and the test is July to September. The files are a U.S. government work, so they aren't under copyright and anyone may use them.
