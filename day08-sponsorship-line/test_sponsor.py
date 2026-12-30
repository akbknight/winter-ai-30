import json
from pathlib import Path

import pytest

import fetch
import prepare
import rules

HERE = Path(__file__).resolve().parent


def said(text: str) -> str:
    return rules.stance({"title": "Analyst", "location": "", "text": text})[0]


@pytest.mark.parametrize("text", [
    "We are unable to sponsor or take over sponsorship of an employment visa at this time.",
    "Candidates must be authorized to work in the U.S. without the need for visa sponsorship now or in the future.",
    "This role is not eligible for visa sponsorship.",
    "No visa sponsorship is available for this position.",
    "Visa sponsorship: No",
    "Must be a U.S. citizen or permanent resident.",
    "U.S. citizenship is required.",
    "This position requires an active Secret security clearance.",
    "Applicants must be U.S. persons as defined by ITAR.",
])
def test_no(text):
    assert said(text) == "no"


@pytest.mark.parametrize("text", [
    "Visa sponsorship is available for this position.",
    "We will consider H-1B transfers.",
    "We are open to sponsoring the right candidate.",
])
def test_yes(text):
    assert said(text) == "yes"


@pytest.mark.parametrize("text", [
    "Applicants must be authorized to work in the United States.",
    "We do not discriminate on the basis of race, religion, citizenship status or national origin.",
    "Will you now or in the future require visa sponsorship?",
    "Must be a U.S. citizen, permanent resident, or otherwise authorized to work in the U.S.",
    "We participate in E-Verify.",
    "Experience with Salesforce and Excel.",
])
def test_not_said(text):
    assert said(text) == "not said"


def test_a_no_anywhere_wins_over_a_yes():
    text = "We sponsor visas for engineering roles. Sales roles are not eligible for sponsorship."
    assert said(text) == "no"


def test_the_quote_is_the_sentence_that_decided():
    answer, quote = rules.stance({"title": "", "location": "", "text": "Great team.\nWe cannot sponsor visas for this role.\nApply today."})
    assert answer == "no" and quote == "We cannot sponsor visas for this role."


def test_example_posting():
    text = (HERE / "examples" / "posting.txt").read_text(encoding="utf-8")
    title, _, rest = text.partition("\n")
    assert rules.stance({"title": title, "location": "", "text": rest})[0] == "no"


def test_long_postings_keep_both_ends():
    text = "a" * 20000 + " We cannot sponsor visas."
    assert said(text) == "no"


def test_greenhouse_feed_is_read_and_unescaped():
    js = {"jobs": [{"id": 7, "title": "Data Analyst", "location": {"name": "Remote - US"}, "offices": [],
                    "content": "&lt;p&gt;We cannot sponsor visas.&lt;/p&gt;&lt;p&gt;Apply&amp;nbsp;now&lt;/p&gt;"}]}
    [row] = fetch.from_greenhouse("example", js)
    assert row["us"] is True and row["id"] == "7" and row["text"] == "We cannot sponsor visas.\nApply now"


def test_load_keeps_us_postings_once(tmp_path):
    import gzip
    rows = [{"system": "greenhouse", "board": "b", "id": str(i), "title": "Analyst", "location": "Denver, CO", "us": us,
             "text": "x" * 400, "pay": None, "workplace": None} for i, us in enumerate([True, True, False, None])]
    f = tmp_path / "p.jsonl.gz"
    with gzip.open(f, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(r) for r in rows))
    assert len(prepare.load([f])) == 1  # the second is the same job in another city; the last two aren't known to be in the U.S.
