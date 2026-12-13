import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import hw4lib as H  # noqa: E402


def test_canonical_reproduces_train():
    tr, te, ss = H.load_data(os.path.join(os.path.dirname(__file__), "..", "data"))
    bad = [(s, a) for s, a in zip(tr.statement, tr.answer) if H.normalize(a, s) != a]
    assert not bad, bad[:5]


def test_parse():
    P = H.parse_number
    assert P("1 220") == 1220
    assert P("17,7") == Fraction("17.7")
    assert P("3/4") == Fraction(3, 4)
    assert P("5 1/2") == Fraction(11, 2)
    assert P("0.30000000000000004") == Fraction(3, 10)
    assert P("0.3333333333333333") == Fraction(1, 3)
    assert P("1e-05") == Fraction(1, 100000)
    assert P("−5") == -5
    assert P("\\frac{9}{10}") == Fraction(9, 10)
    assert P(Fraction(463, 500)) == Fraction(463, 500)
    assert P(92.6) == Fraction("92.6")
    assert P("нема") is None


def test_canonical():
    C = H.canonical
    assert C(Fraction(463, 500), "Обчисли: 926 : 1000") == "463/500"
    assert C(Fraction("0.001012"), "Обчисли: 1,012 : 1000") == "0.001012"
    assert C(Fraction("454.4"), "Обчисли: 4,544 × 100") == "454.4"
    assert C(Fraction(9, 1), "Обчисли: 5,4 + 3,6") == "9"
    assert C(Fraction(1, 3), "5,4") == "1/3"
    assert C(Fraction("-0.5"), "1,5") == "-0.5"


def test_extract_answer():
    E = H.extract_answer
    assert E("Отже 2+2=4.\n**Відповідь:** 1 220 км", "") == "1220"
    assert E("Відповідь: 17,70", "Обчисли: 8,9 + 8,8") == "17.7"
    assert E("бла \\boxed{\\frac{9}{10}}", "") == "9/10"
    assert E("спочатку 5, потім 7", "") == "7"
    assert E("Відповідь: 0,5", "Запиши дріб 1/2") == "1/2"


def test_code_exec():
    t = "План.\n```python\nfrom fractions import Fraction\nprint(Fraction(926, 1000))\n```"
    r = H.answers_from_outputs([t, "```python\nwhile True: pass\n```", "no code", "```python\nx=1/0\n```", "```python\nprint(0.1+0.2)"], "Обчисли: 926 : 1000", "code")
    assert r[0]["pred"] == "463/500"
    assert r[1]["pred"] is None and r[1]["error"] == "timeout"
    assert r[2]["error"] == "no_code"
    assert "ZeroDivision" in r[3]["error"]
    assert r[4]["pred"] == "3/10"  # unterminated block still runs; no decimal comma in statement


def test_vote_and_split():
    assert H.majority(["1", None, "2", "2"]) == "2"
    assert H.majority(["1", "2"]) == "1"
    assert H.majority([None]) is None
    tr, te, ss = H.load_data(os.path.join(os.path.dirname(__file__), "..", "data"))
    a, b = H.make_split(tr)
    a2, b2 = H.make_split(tr)
    assert list(b.id) == list(b2.id) and len(set(a.id) & set(b.id)) == 0
    assert set(b.skill) == set(tr.skill)


def test_prompts():
    tr, te, ss = H.load_data(os.path.join(os.path.dirname(__file__), "..", "data"))
    a, b = H.make_split(tr)
    row = b.iloc[0]
    ex = H.pick_exemplars(a, row, k=3)
    assert len(ex) == 3 and all(e[0]["skill"] == row["skill"] for e in ex)
    msgs = H.build_messages("fewshot", row, ex)
    assert len(msgs) == 7 and msgs[-1]["role"] == "user"


def test_code_block_choice():
    t = "План.\n```python\nprint(2+3)\n```\nВивід:\n```\n5\n```"
    assert H.extract_code(t).strip() == "print(2+3)"
    assert H.extract_code("```\nx = 2\nprint(x)\n```\n```\n2\n```").strip().startswith("x = 2")


def test_school_round():
    R = H.school_round
    assert R(2.5) == 3 and R(3.5) == 4 and R(2450, -2) == 2500 and R(2449, -2) == 2400
    assert R(Fraction(5, 2)) == 3 and R(3.14159, 2) == 3.14 and R(-2.5) == -3
    r = H.answers_from_outputs(["```python\nprint(round(2450 / 100) * 100)\n```"], "", "code")
    assert r[0]["pred"] == "2500"
