import polars as pl

from common import clean, group
from train import lookup


def test_detailed_code_wins():
    assert group("15-2051.01") == "BI analyst"
    assert group("15-2051.00") == "Data scientist"
    assert group("15-2051") == "Data scientist"


def test_unlisted_detail_is_other():
    assert group("15-2051.02") == "Other"
    assert group("29-1229.00") == "Other"
    assert group("13-1081.02") == "Logistics"


def test_clean():
    assert clean("  Senior   BI\tAnalyst ") == "senior bi analyst"


def test_lookup_uses_title_then_most_common():
    train = pl.DataFrame({"title": ["a", "a", "a", "b", "c"], "label": ["X", "X", "Y", "Y", "Y"]})
    by_title, common = lookup(train, pl.DataFrame({"title": ["a", "new"]}))
    assert by_title == ["X", "Y"]
    assert common == ["Y", "Y"]
