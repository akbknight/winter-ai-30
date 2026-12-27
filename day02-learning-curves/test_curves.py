import polars as pl

from curves import ceiling, columns, fit, sample


def test_samples_are_nested_and_repeatable():
    pool = pl.DataFrame({"row": range(100)})
    small, big = set(sample(pool, 10, 1)["row"]), set(sample(pool, 40, 1)["row"])
    assert small < big
    assert small == set(sample(pool, 10, 1)["row"])
    assert small != set(sample(pool, 10, 2)["row"])


def test_asking_for_too_many_rows_gives_all_of_them():
    assert sample(pl.DataFrame({"row": range(5)}), 50, 0).height == 5


def test_ceiling_counts_the_most_common_label():
    table = pl.DataFrame({"title": ["a", "a", "a", "b"], "label": ["X", "X", "Y", "Z"]})
    assert ceiling(table) == 0.75


def test_employer_can_settle_a_title_that_the_title_cannot():
    rows = [(f"data analyst {i}", *who) for i in range(12) for who in (("bank", "BI"), ("lab", "Science"))]
    table = pl.DataFrame(rows, schema=["title", "employer", "label"], orient="row")
    alone = (fit(table, False).predict(columns(table)) == table["label"].to_numpy()).mean()
    both = (fit(table, True).predict(columns(table)) == table["label"].to_numpy()).mean()
    assert alone == 0.5 and both == 1.0
