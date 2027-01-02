import numpy as np

from skills import in_test, pct, rank_of, skills_in, together


def test_whole_words_and_spellings():
    found = skills_in("Write T-SQL and PL/SQL, build Power BI dashboards")
    assert {"SQL", "Power BI", "Dashboards"} <= found
    assert "SQL" not in skills_in("We store data in MySQL and NoSQL")
    assert "MySQL" in skills_in("We store data in MySQL")


def test_excel_the_tool_not_the_verb():
    assert "Excel" in skills_in("Strong Excel skills")
    assert "Excel" in skills_in("advanced excel, pivot tables")
    assert "Excel" not in skills_in("you will excel at finding answers")


def test_r_only_as_the_language():
    assert "R" in skills_in("Python or R for analysis.")
    assert "R" not in skills_in("Support R&D teams and A/R reconciliations")


def test_regression_not_regression_testing():
    assert "Regression" in skills_in("Linear regression and forecasting")
    assert "Regression" not in skills_in("Run regression testing on each release")


def test_dbt_not_the_therapy():
    assert "dbt" in skills_in("Models built in dbt and Snowflake")
    assert "dbt" not in skills_in("Lead DBT groups with patients")


def test_ab_testing_not_any_experimentation():
    assert "A/B testing" in skills_in("Design A/B tests for the checkout page")
    assert "A/B testing" not in skills_in("A culture of learning through experimentation")


def test_the_employer_name_is_not_a_skill():
    assert "Salesforce" not in skills_in("Join Salesforce to build reports", employer="Salesforce")
    assert "Salesforce" in skills_in("Build reports in Salesforce", employer="Northwind")


def test_shares_and_ranks():
    X = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0]], dtype=np.float32)
    out = together(X, ["A", "B", "C"], top=3, min_count=1)
    assert out["heatmap"]["skills"] == ["A", "B", "C"]
    assert out["heatmap"]["share"][0][1] == round(2 / 3, 4)  # 2 of the 3 postings with A also ask for B
    assert rank_of(np.array([[0.1, 0.9, 0.5]]), np.array([2]))[0] == 1
    assert pct(0.645) == 65 and pct(0.6449) == 64


def test_the_split_is_by_employer():
    assert in_test("Northwind Grocers") == in_test("NORTHWIND GROCERS")
    assert 0.1 < sum(in_test(f"Employer {i}") for i in range(2000)) / 2000 < 0.3
