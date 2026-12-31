from truth import check, lost, new_words, numbers

B01 = "Built a Power BI dashboard of weekly store sales for 40 store managers, replacing a 6-hour manual Excel report."
B05 = "Trained 15 coworkers to read the sales dashboard and track their own targets."


def kinds(original, rewrite):
    return sorted((c["kind"], c["what"]) for c in check(original, rewrite))


def test_numbers_read_digits_words_and_scales():
    assert numbers("cut lost sales by 12% on 1,200 items") == {12.0, 1200.0}
    assert numbers("saved $1.5M and three hours") == {1.5e6, 3.0}
    assert numbers("a 6-hour report") == {6.0}


def test_a_faithful_paraphrase_has_nothing_new():
    assert kinds(B01, "Replaced a 6-hour manual Excel report with a weekly Power BI sales dashboard for 40 store managers.") == []


def test_a_changed_number_is_caught():
    assert kinds(B01, "Built a Power BI dashboard for 60 store managers, replacing a 6-hour Excel report.") == [("number", "60")]


def test_a_tool_the_person_lacks_is_marked_as_such():
    found = check(B01, "Built a Power BI dashboard on Snowflake data for 40 store managers, replacing a 6-hour Excel report.")
    assert found == [{"kind": "tool", "what": "snowflake", "on_resume": False}]


def test_a_tool_from_another_bullet_is_still_new_here():
    found = check(B01, "Built a Power BI dashboard from SQL queries for 40 store managers, replacing a 6-hour Excel report.")
    assert found == [{"kind": "tool", "what": "sql", "on_resume": True}]


def test_a_bigger_role_is_caught():
    assert kinds(B05, "Led 15 coworkers in reading the sales dashboard and tracking their own targets.") == [("lead", "led")]


def test_a_new_name_is_caught_but_tool_names_are_not_names():
    assert kinds(B01, "Built a Power BI dashboard for 40 Kroger store managers, replacing a 6-hour Excel report.") == [("name", "Kroger")]


def test_the_simple_method_flags_any_new_word():
    assert new_words(B05, "Taught 15 coworkers to read the sales dashboard.") == {"taught"}


def test_dropped_numbers_and_tools_are_listed():
    assert lost(B01, "Built a dashboard of weekly store sales for store managers.") == [
        {"kind": "number", "what": "6"}, {"kind": "number", "what": "40"},
        {"kind": "tool", "what": "excel"}, {"kind": "tool", "what": "power bi"}]
