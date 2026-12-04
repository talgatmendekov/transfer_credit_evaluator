import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tc.extract import extract_simple  # noqa: E402
from tc.matcher import Matcher  # noqa: E402
from tc.rules import decide, explain  # noqa: E402
from tc.schema import ExternalCourse  # noqa: E402

M = Matcher.load()
DB = ExternalCourse(university="U", code="CMP210", title="Database Systems", ects=6, year_level=2,
                    topics=["relational model", "sql querying", "er modelling", "normalization",
                            "transactions and concurrency", "indexing", "query optimization"],
                    grade="B+", year_taken=2025)


def test_matches_right_course():
    assert M.rank(DB, 1)[0].code == "CS202"


def test_full_credit():
    d, facts, p = decide(DB, M.rank(DB, 1)[0], this_year=2026)
    assert d == "full" and p["full_credit"].value is True


def test_low_grade_no_credit():
    e = ExternalCourse(**{**DB.__dict__, "grade": "D"})
    assert decide(e, M.rank(e, 1)[0], this_year=2026)[0] == "none"


def test_old_course_no_credit():
    e = ExternalCourse(**{**DB.__dict__, "year_taken": 2015})
    assert decide(e, M.rank(e, 1)[0], this_year=2026)[0] == "none"


def test_small_workload_gives_elective():
    e = ExternalCourse(**{**DB.__dict__, "ects": 3})
    assert decide(e, M.rank(e, 1)[0], this_year=2026)[0] == "elective"


def test_russian_5_point_grade():
    e = ExternalCourse(**{**DB.__dict__, "grade": "4"})
    assert decide(e, M.rank(e, 1)[0], this_year=2026)[0] == "full"


def test_missing_grade_goes_to_review():
    e = ExternalCourse(**{**DB.__dict__, "grade": None})
    d, _, p = decide(e, M.rank(e, 1)[0], this_year=2026)
    assert d == "review" and p["grade_ok"].value is None


def test_no_topics_goes_to_review_not_refusal():
    e = ExternalCourse(**{**DB.__dict__, "topics": []})
    assert decide(e, M.rank(e, 1)[0], this_year=2026)[0] == "review"


def test_unrelated_course_no_credit():
    e = ExternalCourse(title="World History", ects=6, topics=["ancient civilizations", "world wars", "cold war"],
                       grade="A", year_taken=2025)
    assert decide(e, M.rank(e, 1)[0], this_year=2026)[0] == "none"


def test_template_parser_and_explanation():
    text = ("University: X\nCourse: CMP210 — Database Systems\nECTS: 6\nTotal hours: 180\nYear of study: 2\n"
            "Topics:\n- relational model\n- sql queries\n- normalization\n- transactions\n- indexing\n\n"
            "Grade: B\nCompleted: 2025\n")
    e = extract_simple(text)
    assert e.code == "CMP210" and e.ects == 6 and e.grade == "B" and len(e.topics) == 5
    d, _, p = decide(e, M.rank(e, 1)[0], this_year=2026)
    assert any("match_probability" in line for line in explain("full_credit", p))
