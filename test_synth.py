"""Independent re-check of synthetic answers: re-compute from the statement text where it is mechanical."""
import os
import re
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import hw4lib as H  # noqa: E402
import synth  # noqa: E402

SUP = str.maketrans({"²": "**2", "³": "**3", "⁴": "**4", "⁵": "**5"})


def num(s):
    return Fraction(s.replace(",", "."))


def recheck(skill, st):
    if st.startswith("Обчисли: "):
        e = st[len("Обчисли: "):].translate(SUP).replace("×", "*").replace(":", "/")
        e = re.sub(r"(\d+(?:,\d+)?)", lambda m: f"Fraction('{m.group(1).replace(',', '.')}')", e)
        e = e.replace("**Fraction('", "**int('")
        return eval(e, {"Fraction": Fraction})
    m = re.match(r"Розв'яжи рівняння: (.*) = (\d+)$", st)
    if m:
        lhs, rhs = m.group(1).replace("×", "*").replace(":", "/"), int(m.group(2))
        for x in range(0, 20000):
            try:
                if eval(lhs, {"x": Fraction(x)}) == rhs:
                    return Fraction(x)
            except ZeroDivisionError:
                pass
    m = re.match(r"Знайди (\d+)% від числа (\d+)\.", st)
    if m:
        return Fraction(int(m.group(1)) * int(m.group(2)), 100)
    m = re.match(r"Округли число (\d+) до (\w+)\.", st)
    if m:
        p = {"десятків": 10, "сотень": 100, "тисяч": 1000}[m.group(2)]
        return Fraction(round(int(m.group(1)) / p + 1e-9) * p)
    return None


def test_synthetic_answers():
    rows = synth.generate(per_skill=300, seed=7)
    checked = 0
    for r in rows:
        assert H.normalize(r["answer"], r["statement"]) == r["answer"], r
        v = recheck(r["skill"], r["statement"])
        if v is not None:
            assert H.canonical(Fraction(v), r["statement"]) == r["answer"], r
            checked += 1
    assert checked > 3000
    assert all(not r["answer"].startswith("-") for r in rows)


def test_exclusion():
    rows = synth.generate(per_skill=50, seed=1)
    ex = {rows[0]["statement"]}
    rows2 = synth.generate(per_skill=50, seed=1, exclude=ex)
    assert rows[0]["statement"] not in {r["statement"] for r in rows2}
