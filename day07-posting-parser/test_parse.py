import json

import evaluate
import fetch
import model
import prepare
import rules


def test_pay_range_with_words_around_it():
    t = "We raised $50 million. The base salary range is $120,000 - $150,000 per year, plus a $5,000 signing bonus."
    assert rules.pay(t) == {"pay_min": 120000, "pay_max": 150000, "pay_period": "year"}


def test_pay_in_thousands_and_by_the_hour():
    assert rules.pay("Compensation: $120K\u2013$150K") == {"pay_min": 120000, "pay_max": 150000, "pay_period": "year"}
    assert rules.pay("Compensation: $120-150K a year")["pay_min"] == 120000
    assert rules.pay("Pay rate: $25.50 to $30/hr") == {"pay_min": 25.5, "pay_max": 30, "pay_period": "hour"}
    assert rules.pay("Salary: USD 95,000") == {"pay_min": 95000, "pay_max": 95000, "pay_period": "year"}


def test_pay_skips_bonuses_funding_and_benefits():
    assert rules.pay("A $2,000 learning stipend and a $500 home office allowance.")["pay_min"] is None
    assert rules.pay("We closed a $30M round in 2025.")["pay_min"] is None
    assert rules.pay("No pay listed here.")["pay_min"] is None


def test_pay_reads_the_word_next_to_each_amount():
    assert rules.pay("Base Salary: $125,000-$200,000 USD\nOn-Target Earnings (OTE): $250,000-$400,000 USD")["pay_max"] == 200000
    assert rules.pay("The OTE for this role is $170k ($85k base / $85k variable).") == {"pay_min": 85000, "pay_max": 85000, "pay_period": "year"}
    assert rules.pay("Our estimate of the pay range is USD$23.60 - USD$26.90.") == {"pay_min": 23.6, "pay_max": 26.9, "pay_period": "hour"}
    assert rules.pay("Base Salary Range: $150,000/yr to $220,000/yr + equity") == {"pay_min": 150000, "pay_max": 220000, "pay_period": "year"}
    assert rules.pay("$95,000-$120,000 + signing bonus") == {"pay_min": 95000, "pay_max": 120000, "pay_period": "year"}
    assert rules.pay("Salary range: 90,000 - 110,000 depending on experience")["pay_max"] == 110000


def test_pay_spans_levels():
    t = "For undergraduate interns the hourly rate is $25-$32\nFor graduate interns the hourly rate is $35-$38"
    assert rules.pay(t) == {"pay_min": 25, "pay_max": 38, "pay_period": "hour"}


def test_workplace_rules():
    assert rules.workplace("", "This is a hybrid role, 3 days in the office.") == "hybrid"
    assert rules.workplace("", "You'll build our hybrid cloud platform. On-site in Austin.") == "onsite"
    assert rules.workplace("", "This role is not remote.") == "onsite"
    assert rules.workplace("Remote - US", "Join us.") == "remote"
    assert rules.workplace("", "This position is fully remote.") == "remote"
    assert rules.workplace("", "Join a great team.") == "unknown"
    assert rules.workplace("", "We're in the office 5 days a week. This is not a hybrid role.") == "onsite"
    assert rules.workplace("", "Twice a week in the office in Denver.") == "hybrid"
    assert rules.workplace("", "We win by collaborating in-person. For those in the office: lunch every day.") == "unknown"


def test_long_postings_keep_their_start_and_end():
    text = "start " + "x" * 20000 + " end"
    cut = rules.cut(text)
    assert cut.startswith("start") and cut.endswith("end") and len(cut) < 12100


def test_example_posting():
    post = {"title": "Data Analyst", "location": "Columbus, OH", "text": open("examples/posting.txt", encoding="utf-8").read()}
    assert rules.parse(post) == {"pay_min": 68000, "pay_max": 82000, "pay_period": "year", "workplace": "hybrid"}


def test_answer_key_check():
    assert prepare.amounts("$120K to $150,000.50 and 401(k)") >= {120000.0, 150000.5, 401.0}
    post = {"text": "Pay: $70,000 - $90,000", "pay": {"min": 70000, "max": 90000}}
    assert prepare.stated(post)
    assert not prepare.stated({**post, "pay": {"min": 70000, "max": 95000}})


def test_feeds_become_postings():
    ashby = {"jobs": [{"id": "a1", "title": "Analyst", "isListed": True, "location": "Denver", "workplaceType": "Hybrid",
                       "address": {"postalAddress": {"addressCountry": "United States"}}, "descriptionPlain": "Text",
                       "compensation": {"summaryComponents": [{"compensationType": "Salary", "interval": "1 YEAR", "currencyCode": "USD", "minValue": 80000, "maxValue": 95000},
                                                              {"compensationType": "EquityPercentage", "minValue": 0.1, "maxValue": 0.2}]}},
                      {"id": "a2", "title": "Hidden", "isListed": False}]}
    [a] = fetch.from_ashby("b", ashby)
    assert a["pay"] == {"min": 80000, "max": 95000, "period": "year", "currency": "USD"} and a["workplace"] == "hybrid" and a["us"] is True
    lever = [{"id": "l1", "text": "Analyst", "country": "US", "workplaceType": "unspecified", "categories": {"location": "Austin"},
              "descriptionPlain": "Intro", "lists": [{"text": "You will", "content": "<li>Build <b>reports</b></li>"}],
              "salaryRange": {"min": 30, "max": 35, "currency": "USD", "interval": "per-hour-wage"}}]
    [b] = fetch.from_lever("b", lever)
    assert b["pay"]["period"] == "hour" and b["workplace"] is None and "Build reports" in b["text"]


def test_model_answers_are_tidied():
    assert model.tidy({"pay_min": 0, "pay_max": 0, "pay_period": "none", "workplace": "remote"}) == {"pay_min": None, "pay_max": None, "pay_period": None, "workplace": "remote"}
    assert model.tidy({"pay_min": 150000, "pay_max": 120000, "pay_period": "year", "workplace": "onsite"})["pay_min"] == 120000
    assert model.tidy({"pay_min": 0, "pay_max": 90000, "pay_period": "none", "workplace": "unknown"}) == {"pay_min": 90000, "pay_max": 90000, "pay_period": None, "workplace": "unknown"}


class FakeReply:
    status_code = 200
    text = ""

    def raise_for_status(self):
        pass

    def json(self):
        return {"message": {"content": json.dumps({"pay_min": 68000, "pay_max": 82000, "pay_period": "year", "workplace": "hybrid"})}}


class FakeClient:
    def __init__(self):
        self.sent = None

    def post(self, url, json=None, timeout=None):
        self.sent = json
        return FakeReply()


def test_model_request_asks_for_the_schema():
    c = FakeClient()
    got = model.parse(c, "some-model", {"title": "Analyst", "location": "", "text": "Pay $68,000 - $82,000"})
    assert got["pay_min"] == 68000 and got["workplace"] == "hybrid"
    assert c.sent["format"] == model.SCHEMA and c.sent["options"]["temperature"] == 0 and "Pay $68,000" in c.sent["messages"][0]["content"]


def test_scoring():
    truth = {"min": 100000, "max": 120000, "period": "year"}
    g = lambda lo, hi, per: {"pay_min": lo, "pay_max": hi, "pay_period": per, "workplace": "unknown"}
    assert evaluate.pay_outcome(g(100000, 120000, "year"), truth) == "right"
    assert evaluate.pay_outcome(g(100200, 120000, "year"), truth) == "right"
    assert evaluate.pay_outcome(g(100000, 120000, "hour"), truth) == "right numbers, wrong period"
    assert evaluate.pay_outcome(g(None, None, None), truth) == "said none"
    assert evaluate.pay_outcome(g(90000, 120000, "year"), truth) == "wrong numbers"
    posts = [{"id": "1", "for_pay": True, "for_workplace": True, "pay": truth, "workplace": "remote"},
             {"id": "2", "for_pay": False, "for_workplace": True, "pay": None, "workplace": "onsite"}]
    s = evaluate.score(posts, {"1": {**g(100000, 120000, "year"), "workplace": "remote"}, "2": g(None, None, None)})
    assert s["pay"]["share"] == 1.0 and s["workplace"]["right"] == 1 and s["workplace"]["answered"] == 1
