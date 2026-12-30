# Day 8: what a job posting says about visa sponsorship

Can a list of phrases read what a job posting says about sponsoring a work visa as well as a small AI model running on a laptop? Almost, except on the postings that offer it. On 200 postings from employers that nothing here was built on, the phrase list got 90.5% right, NVIDIA's Nemotron 3 Nano 4B 85.0% and Qwen3 4B 92.5%. The phrase list first, then Qwen where the list found nothing, got 94.5%. Qwen found all 12 postings that offer sponsorship; the phrase list found 4.

Then the phrase list read all 62,765 U.S. postings from 1,741 employers' job boards. 27.0% of them say no, and 64% of those never mention sponsorship or a visa: they ask for U.S. citizenship, a green card, U.S.-person status or a security clearance.

![Right and wrong answers for each method on the test, and the share of postings that say no by kind of job](sponsorship.png)

| Method | Right | No's found | No's right | Yes's found | Yes's right | Seconds a posting |
|---|---|---|---|---|---|---|
| Phrase list | 90.5% | 94 of 101 | 94 of 101 | 4 of 12 | 4 of 7 | 0.0015 |
| Nemotron 3 Nano 4B | 85.0% | 79 of 101 | 79 of 82 | 10 of 12 | 10 of 14 | 0.885 |
| Phrase list, then Nemotron | 90.5% | 97 of 101 | 97 of 107 | 7 of 12 | 7 of 13 | |
| Qwen3 4B Instruct | 92.5% | 86 of 101 | 86 of 86 | 12 of 12 | 12 of 12 | 0.893 |
| Phrase list, then Qwen | 94.5% | 97 of 101 | 97 of 104 | 9 of 12 | 9 of 12 | |
| Always "no" | 50.5% | 101 of 101 | 101 of 200 | 0 of 12 | | |

The test is 200 postings from 133 employers that were only used for the test: 101 say no, 12 say yes and 87 say neither. "No's found" counts how many of the 101 a method caught, and "no's right" how many of its own no's were right. Seconds are medians: the models ran on a laptop's RTX 3070 Ti graphics card with 8 GB, the phrase list on its processor. All of it is in `results.json`, the building-set scores are in `results-dev.json`, and the full count is in `census.json`.

## The three answers

"No" means the posting says the job won't sponsor a visa, now or later, or the job needs U.S. citizenship, a green card, U.S.-person status under export rules (ITAR or EAR), or a security clearance, held or obtainable. Each of these shuts out someone who needs a visa to work. "Yes" means sponsorship is available, possible or decided case by case, or listed as a benefit. "Not said" is everything else, including "must be authorized to work in the U.S." on its own, equal opportunity lines that list citizenship status, and E-Verify notices.

## What it found

- Qwen never gave a wrong no or a wrong yes. All 15 of its misses were no's it called "not mentioned", and all 15 were export or clearance lines, such as a policy of hiring only U.S. persons or a requirement to be eligible for a Secret clearance.
- The phrase list was good on the no's: it found 94 of the 101, and 94 of its 101 no's were right. The yes's were its weak spot. It found 4 of the 12, missing a bare "Visa sponsorships" bullet and "We can support with visa processes", and 3 of its 7 yes's were wrong: one employer writes that it "may not be able to ... support future H-1B sponsorship", and the list read "H-1B sponsorship" as an offer.
- In the list, a no anywhere in a posting beats a yes, because postings that sponsor some jobs often say which ones they won't. That got one employer backwards: "We do sponsor visas!", followed by a line saying they can't for every role, came out as a no.
- The phrase list first, then Qwen where the list found nothing, got 189 of 200, the best overall, because the list catches the no's Qwen misses. It also keeps the list's wrong yes's, so for the yes's alone, Qwen by itself is better.
- The wording of the question mattered. On the building set, with the answers named "no", "yes" and "not said", both models often answered "no" for postings that said nothing. Renaming the answers "won't sponsor", "may sponsor" and "not mentioned", and having the model quote its sentence before it answers, took Nemotron from 33 to 39 of 50 and Qwen from 34 to 42.
- Across all 62,765 postings, 16,929 (27.0%) say no. 12,431 of those say no by asking for citizenship, a clearance or U.S.-person status (10,857 never use the words sponsor, visa, H-1B or immigration at all), and 4 employers make up half of them, all defense, space or federal contractors. The 4,498 no's about sponsorship itself are spread wider: it takes 10 employers to make up half.
- Most employers say nothing either way: 1,217 of the 1,741 never say yes or no on any posting. 485 say no on at least one posting, 139 on every posting, and 57 say yes on at least one.
- Engineering postings say no most often (35.4%), then analysts and data scientists (31.0%) and internships and new-graduate jobs (29.0%). Sales, marketing, finance and product postings are between 11% and 14%, and health care is at 2.9%. A few large employers move these shares, because they post the most jobs.
- The phrase list takes about 1.5 milliseconds a posting, so all 62,765 take under two minutes on the laptop's processor. At 0.9 seconds a posting, a model would need over 15 hours.

## How it works

- `fetch.py` reads public job feeds from [Ashby](https://developers.ashbyhq.com/docs/public-job-posting-api), [Lever](https://github.com/lever/postings-api) and [Greenhouse](https://docs.greenhouse.io/job-board.html), three hiring systems that publish their customers' open jobs for job boards to read, without a login. It keeps each posting's title, location and text, and asks each site for at most one board a second.
- `prepare.py` keeps U.S. postings with at least 300 characters of text, each job once (Greenhouse lists a job once for each city). It splits the employers, not the postings, into a building set (a third) and a test set (two thirds) with a fixed shuffle, so the test has only employers whose wording nothing was tuned on. Then it draws 50 postings for the building set, from 41 employers, and 200 for the test, from 133. Three in five come from postings that use a word about sponsorship (sponsor, visa, H-1B, immigration) and two in five from postings that only mention work authorization, citizenship, clearances or export rules, with at most 3 from any one employer in each group.
- `rules.py` is the phrase list. A net of words picks out the sentences that might be about the right to work. Ten patterns read a no ("unable to sponsor", "must be a U.S. citizen", "ability to obtain a Secret clearance", "U.S. person" next to ITAR) and five read a yes. A no anywhere wins. "Must be a citizen, a permanent resident or otherwise authorized to work" doesn't count as a no, since it lets visa holders in, and a question to the applicant ("Will you now or in the future require sponsorship?") doesn't count as a yes.
- `model.py` asks a model running in [Ollama](https://ollama.com) the same question, with structured output: the model has to return the sentence it relied on, then one of the three answers. Both models run at temperature 0 with thinking off.
- `sheet.py` prints what the answer key was written from: each sampled posting's title and the sentences the net caught, and no method's answer.
- `evaluate.py` scores every method against the answer key. The phrase list and the prompt were tuned on the building set and frozen before the test was labeled or run. It rests the graphics card when it reaches 87 degrees C.
- `census.py` runs the phrase list over every U.S. posting and counts the answers by kind of job, from words in the title. The test caught the list misreading four sentences that a few employers put on every posting: 1,109 postings, nearly all at five employers. The count gives those postings the answer the key gives each sentence, and `census.json` keeps both counts.
- `plot.py` draws `sponsorship.png`.

## The answer key

The answer key was written by Claude, the AI model that wrote this code, posting by posting, from what `sheet.py` prints. That happened after the phrase list and the prompt were frozen and before any method was run on the test. A few kinds of sentence needed a decision, and each got the same answer everywhere:

- An offer that "may be conditioned on" receiving export-controlled technology "without sponsorship for an export license" is not said: it is a condition, and it asks for no U.S.-person status.
- The common ITAR line, which asks for a U.S. citizen, permanent resident, refugee or asylee, or someone eligible for the State Department's authorization, is no.
- "Certain positions may be eligible for visa sponsorship" is yes, and so is "We do sponsor visas!" followed by a note that not every role qualifies.
- "May not be able to ... support future H-1B sponsorship" is no.

After scoring, every posting where a method disagreed with the key was read again. One label was wrong. A posting says "We can only hire permanent US residents at this time", a sentence the net missed because it looks for "permanent resident", so the sheet never showed it; Qwen quoted it. That label is now no. With the first key, the five methods in the table, in order, got 182, 171, 182, 184 and 188 of 200. A wider word search of every "not said" and "yes" posting found no other hidden line.

## Run it

```
pip install -r requirements.txt
python -m pytest -q
python rules.py examples/posting.txt
python model.py examples/posting.txt              # needs Ollama and: ollama pull nemotron-3-nano:4b
python fetch.py examples/boards.txt               # one board per line: "ashby <name>", "lever <name>" or "greenhouse <name>"
python prepare.py
python sheet.py --set dev > ../data/sheet-dev.txt # write the answer key from this, as ../data/sp-labels.json
python evaluate.py --set dev                      # also needs: ollama pull qwen3:4b-instruct-2507-q4_K_M
python census.py
python plot.py
```

`examples/boards.txt` holds Ashby's and Greenhouse's own job boards, enough to try each step in a few minutes. With two employers, one goes to each set, and in December 2026 only Greenhouse's postings mentioned the right to work, which put all of them in the test: on that list, use `--set test` for `sheet.py` and `evaluate.py`. The results here came from 1,741 boards. The answer key is a JSON file, `{"dev": {"<system>:<id>": "no"}}`, with "no", "yes" or "not said" for each posting on the sheet. Do the same with `--set test` once the phrase list and the prompt are settled. `evaluate.py` keeps every model answer in `../data/sp-answers.jsonl`, so a second run only asks for what is missing. `plot.py` draws `sponsorship.png` from `results.json`, the full test, and `census.json`.

## Data and license

The postings belong to the employers who wrote them, so this folder holds no posting text, no list of jobs and no list of boards beyond Ashby's and Greenhouse's own: only the code, the counts and the scores. The example posting is made up. Ashby, Lever and Greenhouse document these feeds as public, and none of them asks for a key.

## Limits

- One reader wrote the answer key: Claude, which also wrote the phrase list. The key was written from the sentences the list's own net picked out, so a line worded unlike any of its words could be missed by the key and the list together. The one such line found is fixed, as above.
- The test only has postings that use at least one of the net's words, about half of all postings, and three in five of its postings mention sponsorship. Scores on every posting would be different, since most postings say nothing.
- The boards come from public lists of companies that hire new graduates, and about half of those companies show up in public H-1B filing data. Defense and space companies post a lot of jobs. The shares here are for these boards, not for all U.S. jobs.
- Many employers put the same lines on every posting, so one misread sentence can move hundreds of postings, as the four in `census.py` show.
- "Not said" doesn't mean yes. Plenty of employers that sponsor never say so in a posting, and some that say nothing won't.
- With 200 test postings, a gap of a few points between methods is within chance.
- One prompt, two small models at temperature 0, no worked examples. This reads what postings say; it isn't legal advice about anyone's visa.
