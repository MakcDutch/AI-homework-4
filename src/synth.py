"""Synthetic grade-5 problems with verified answers — our own generators (no dataset code is used).

Each generator returns (statement, exact value as Fraction). The answer string is produced by the same canonical
formatter as for the models (hw4lib.canonical). Problems whose statement occurs in val/test are dropped by
`generate(..., exclude=...)`, so synthetic data never contains a validation or test problem.

The templates imitate the wording of the 29 skills of the dataset and add a few paraphrases for diversity.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction

from hw4lib import canonical

F = Fraction


def plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(n)
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def dec(x: Fraction) -> str:
    """Fraction with a finite decimal expansion -> '12,34' (Ukrainian decimal comma)."""
    s = canonical(x, "1,1")
    return s.replace(".", ",")


def rand_dec(r: random.Random, lo: int, hi: int, places: int) -> Fraction:
    return F(r.randint(lo * 10**places, hi * 10**places), 10**places)


# --------------------------------------------------------------------------- natural numbers


def g_add(r):
    a, b = r.randint(100, 999), r.randint(100, 999)
    if r.random() < 0.25:
        a, b = r.randint(1000, 9999), r.randint(100, 9999)
    return f"Обчисли: {a} + {b}", F(a + b)


def g_sub(r):
    a = r.randint(200, 999) if r.random() < 0.75 else r.randint(1000, 9999)
    b = r.randint(100, a - 1)
    return f"Обчисли: {a} - {b}", F(a - b)


def g_mul(r):
    a = r.randint(12, 999)
    b = r.randint(2, 9) if r.random() < 0.3 else r.randint(11, 99)
    return f"Обчисли: {a} × {b}", F(a * b)


def g_div(r):
    b = r.randint(2, 9) if r.random() < 0.8 else r.randint(11, 25)
    q = r.choice([r.randint(101, 999), r.randint(1001, 9999), int(f"{r.randint(1, 9)}0{r.randint(1, 9)}"), int(f"{r.randint(1, 9)}{r.randint(0, 9)}0{r.randint(1, 9)}")])
    return f"Обчисли: {q * b} : {b}", F(q)


def g_divrem(r):
    b = r.randint(3, 12)
    a = r.randint(b * 3, 200)
    if a % b == 0:
        a += r.randint(1, b - 1)
    if r.random() < 0.5:
        return f"Знайди неповну частку від ділення {a} на {b}.", F(a // b)
    return f"Знайди остачу від ділення {a} на {b}.", F(a % b)


def g_divtest(r):
    d = r.choice([2, 3, 5, 9, 10])
    nums = [r.randint(100, 999) for _ in range(8)]
    k = sum(1 for x in nums if x % d == 0)
    return f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?", F(k)


def g_gcd(r):
    g = r.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20])
    while True:
        a, b = g * r.randint(2, 12), g * r.randint(2, 12)
        if a != b and math.gcd(a, b) >= 2:
            break
    return f"Знайди найбільший спільний дільник чисел {a} і {b}.", F(math.gcd(a, b))


def g_lcm(r):
    while True:
        a, b = r.randint(4, 81), r.randint(4, 81)
        if a != b and math.gcd(a, b) > 1 and a * b // math.gcd(a, b) <= 1000:
            break
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", F(a * b // math.gcd(a, b))


def g_order(r):
    b, c = r.randint(2, 15), r.randint(2, 9)
    if r.random() < 0.5:
        a = r.randint(10, 99)
        return f"Обчисли: {a} + {b} × {c}", F(a + b * c)
    a = r.randint(b * c + 1, b * c + 80)
    return f"Обчисли: {a} - {b} × {c}", F(a - b * c)


def g_power(r):
    e = r.choices([2, 3, 4, 5], [6, 3, 1.5, 1])[0]
    base = {2: r.randint(2, 25), 3: r.randint(2, 10), 4: r.randint(2, 6), 5: r.randint(2, 4)}[e]
    sup = "²³⁴⁵"[e - 2]
    k = r.random()
    if k < 0.3:
        return f"Обчисли: {base}{sup}", F(base**e)
    c = r.randint(1, 30)
    if k < 0.75 or base**e <= c:
        return f"Обчисли: {base}{sup} + {c}", F(base**e + c)
    return f"Обчисли: {base}{sup} - {c}", F(base**e - c)


def g_round(r):
    place, word = r.choice([(10, "десятків"), (100, "сотень"), (1000, "тисяч")])
    n = r.randint(place * 3, 999999) if place > 10 else r.randint(100, 99999)
    if r.random() < 0.15:  # tricky: digit 5 / carry
        n = (n // place) * place + place // 2 + (r.randint(0, place // 2 - 1) if place > 10 else 0)
    return f"Округли число {n} до {word}.", F((n + place // 2) // place * place)


def g_eq_add(r):
    x, a = r.randint(5, 500), r.randint(5, 500)
    k = r.randrange(4)
    if k == 0:
        return f"Розв'яжи рівняння: x + {a} = {x + a}", F(x)
    if k == 1:
        return f"Розв'яжи рівняння: {a} + x = {x + a}", F(x)
    if k == 2:  # x - a = b  -> x = a + b
        b = r.randint(5, 500)
        return f"Розв'яжи рівняння: x - {a} = {b}", F(a + b)
    c = x + a  # c - x = a -> x
    return f"Розв'яжи рівняння: {c} - x = {a}", F(x)


def g_eq_mul(r):
    x, a = r.randint(2, 40), r.randint(2, 12)
    k = r.randrange(4)
    if k == 0:
        return f"Розв'яжи рівняння: x × {a} = {x * a}", F(x)
    if k == 1:
        return f"Розв'яжи рівняння: {a} × x = {x * a}", F(x)
    if k == 2:  # x : a = b
        return f"Розв'яжи рівняння: x : {a} = {x}", F(a * x)
    return f"Розв'яжи рівняння: {x * a} : x = {a}", F(x)


# --------------------------------------------------------------------------- fractions and decimals


def g_mixed(r):
    d = r.randint(2, 12)
    n = d * r.randint(1, 12) + r.randint(1, d - 1)
    if r.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {n}/{d}.", F(n // d)
    return f"Запиши неправильний дріб {n}/{d} мішаним числом. Яка в нього дробова частина?", F(n % d, d)


def g_reduce(r):
    while True:
        a, b = r.randint(1, 15), r.randint(2, 16)
        if a < b and math.gcd(a, b) == 1:
            break
    k = r.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20])
    n, d = a * k, b * k
    t = r.randrange(3)
    if t == 0:
        return f"Скороти дріб {n}/{d} повністю. Який чисельник має скорочений дріб?", F(a)
    if t == 1:
        return f"Скороти дріб {n}/{d} повністю. Який знаменник має скорочений дріб?", F(b)
    return f"На яке найбільше число можна скоротити дріб {n}/{d}?", F(k)


def g_dadd(r):
    p = r.choice([1, 1, 2])
    a, b = rand_dec(r, 1, 9 if p == 1 else 30, p), rand_dec(r, 1, 9, r.choice([1, p]))
    if r.random() < 0.3:
        a, b = rand_dec(r, 1, 99, 2), rand_dec(r, 1, 50, 1)
    return f"Обчисли: {dec(a)} + {dec(b)}", a + b


def g_dsub(r):
    while True:
        a, b = rand_dec(r, 2, 30, 2), rand_dec(r, 1, 29, 1)
        if a > b and a.denominator > 10:
            break
    return f"Обчисли: {dec(a)} - {dec(b)}", a - b


def g_dmul10(r):
    k = r.choice([10, 100, 1000])
    if r.random() < 0.85:
        a = rand_dec(r, 0, 999, r.choice([1, 2, 3]))
        if a == 0 or a.denominator == 1:
            a += F(r.randint(1, 9), 10)
        if r.random() < 0.5:
            return f"Обчисли: {dec(a)} × {k}", a * k
        return f"Обчисли: {dec(a)} : {k}", a / k
    n = r.randint(11, 999)
    if n % 10 == 0:
        n += 1
    if r.random() < 0.5:
        return f"Обчисли: {n} : {k}", F(n, k)  # integer input -> answer is a fraction a/b
    return f"Обчисли: {n} × {k}", F(n * k)


def g_pct(r):
    p = r.choice([5, 10, 20, 25, 40, 50, 60, 75])
    t = r.randrange(6)
    base = r.randint(2, 200) * (100 // math.gcd(100, p))
    part = base * p // 100
    if t == 0:
        return f"Знайди {p}% від числа {base}.", F(part)
    if t == 1:
        return f"Довжина маршруту {base} км. Туристи вже пройшли {p}% маршруту. Скільки кілометрів вони пройшли?", F(part)
    if t == 2:
        return f"Ціна товару {base} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", F(part)
    if t == 3:
        return f"Знижка становить {p}% від ціни, і це {part} грн. Скільки гривень коштував товар без знижки?", F(base)
    if t == 4:
        return f"Знайди число, якщо його {p}% становлять {part}.", F(base)
    return f"Туристи пройшли {p}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?", F(base)


# --------------------------------------------------------------------------- units

LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1_000_000}
LEN_ACC = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
LEN_LOC = {"мм": "міліметрах", "см": "сантиметрах", "дм": "дециметрах", "м": "метрах", "км": "кілометрах"}
MASS = {"г": 1, "кг": 1000, "ц": 100_000, "т": 1_000_000}
MASS_ACC = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
MASS_LOC = {"г": "грамах", "кг": "кілограмах", "ц": "центнерах", "т": "тоннах"}
TIME = {"с": 1, "хв": 60, "год": 3600}
TIME_ACC = {"с": "секунди", "хв": "хвилини", "год": "години"}
TIME_LOC = {"с": "секундах", "хв": "хвилинах", "год": "годинах"}


def _convert(r, units, acc, loc, pairs):
    big, small = r.choice(pairs)
    ratio = units[big] // units[small]
    if r.random() < 0.35:  # compound: "Запиши в см: 3 дм 4 см"
        a, b = r.randint(1, 30), r.randint(1, ratio - 1)
        return f"Запиши в {loc[small]}: {a} {big} {b} {small}.", F(a * ratio + b)
    if r.random() < 0.5:
        a = r.randint(1, 60)
        return f"Переведи {a} {big} у {acc[small]}.", F(a * ratio)
    a = r.randint(1, 60)
    return f"Переведи {a * ratio} {small} у {acc[big]}.", F(a)


def g_len(r):
    return _convert(r, LEN, LEN_ACC, LEN_LOC, [("км", "м"), ("м", "см"), ("м", "дм"), ("дм", "см"), ("см", "мм"), ("м", "мм")])


def g_mass(r):
    return _convert(r, MASS, MASS_ACC, MASS_LOC, [("кг", "г"), ("т", "кг"), ("ц", "кг"), ("т", "ц")])


def g_time(r):
    return _convert(r, TIME, TIME_ACC, TIME_LOC, [("год", "хв"), ("хв", "с")])


# --------------------------------------------------------------------------- geometry


def g_area(r):
    s = r.randint(2, 30)
    u = r.choice(["мм", "см", "дм", "м", "км"])
    obj = r.choice(["квадрата", "квадрата", "квадратного аркуша", "квадратної ділянки", "квадратної кімнати"])
    if r.random() < 0.6:
        return f"Площа {obj} дорівнює {s * s} {u}². Знайди довжину сторони.", F(s)
    a, b = r.randint(2, 40), r.randint(2, 40)
    if r.random() < 0.5:
        return f"Довжина прямокутника {a} {u}, ширина {b} {u}. Знайди його площу.", F(a * b)
    return f"Площа прямокутника дорівнює {a * b} {u}², а його довжина {a} {u}. Знайди ширину.", F(b)


def g_perim(r):
    u = r.choice(["мм", "см", "дм", "м", "км"])
    if r.random() < 0.6:
        s = r.randint(2, 70)
        obj = r.choice(["квадрата", "квадрата", "квадратного аркуша", "квадратної ділянки"])
        return f"Периметр {obj} дорівнює {4 * s} {u}. Знайди довжину сторони.", F(s)
    a, b = r.randint(2, 60), r.randint(2, 60)
    if r.random() < 0.5:
        return f"Довжина прямокутника {a} {u}, а ширина {b} {u}. Знайди його периметр.", F(2 * (a + b))
    return f"Периметр прямокутника дорівнює {2 * (a + b)} {u}, а його довжина {a} {u}. Знайди ширину.", F(b)


def g_vol(r):
    u = r.choice(["см", "дм", "м"])
    t = r.randrange(3)
    if t == 0:
        S, h = r.randint(4, 100), r.randint(2, 12)
        return f"Об'єм прямокутного паралелепіпеда дорівнює {S * h} {u}³, площа його основи {S} {u}². Знайди висоту.", F(h)
    if t == 1:
        a = r.randint(2, 12)
        return f"Знайди об'єм куба з ребром {a} {u}.", F(a**3)
    a, b, c = r.randint(2, 15), r.randint(2, 15), r.randint(2, 15)
    obj = r.choice(["Ящик", "Басейн", "Акваріум", "Контейнер", "Бак"])
    return f"{obj} має форму прямокутного паралелепіпеда з довжиною {a} {u}, шириною {b} {u} і висотою {c} {u}. Знайди його об'єм.", F(a * b * c)


# --------------------------------------------------------------------------- averages and motion


def g_avg(r):
    k = r.choice([3, 4, 5])
    m = r.randint(5, 60)
    xs = [r.randint(max(1, m - 20), m + 20) for _ in range(k - 1)]
    last = m * k - sum(xs)
    if last <= 0:
        return g_avg(r)
    xs.append(last)
    r.shuffle(xs)
    t = r.randrange(5)
    if t == 0:
        return f"Знайди середнє арифметичне чисел {', '.join(map(str, xs[:-1]))} і {xs[-1]}.", F(m)
    if t == 1:
        return f"Протягом кількох днів вимірювали довжину тіні дерева: {', '.join(f'{x} см' for x in xs)}. Знайди середню довжину тіні в сантиметрах.", F(m)
    if t == 2:
        return f"Температура повітря протягом кількох днів: {', '.join(f'{x} °C' for x in xs)}. Знайди середню температуру в градусах Цельсія.", F(m)
    if t == 3:
        return f"У кількох відрах було води: {', '.join(f'{x} л' for x in xs)}. Скільки літрів води в середньому було в одному відрі?", F(m)
    return f"Маса кількох кавунів: {', '.join(f'{x} кг' for x in xs)}. Знайди середню масу одного кавуна в кілограмах.", F(m)


MOVERS = [  # (who, verb steady, verb uniform, speed unit, dist unit, time unit, time unit gen. pl.)
    ("Катер", "пливе", "пливе", "км/год", "км", "год", "годин"),
    ("Яхта", "пливе", "пливе", "км/год", "км", "год", "годин"),
    ("Потяг", "рухається", "рухається", "км/год", "км", "год", "годин"),
    ("Автобус", "їде", "їде", "км/год", "км", "год", "годин"),
    ("Електричка", "рухається", "рухається", "км/год", "км", "год", "годин"),
    ("Велосипедист", "їде", "їде", "км/год", "км", "год", "годин"),
    ("Літак", "летить", "летить", "км/год", "км", "год", "годин"),
    ("Туристична група", "йде", "йде", "км/год", "км", "год", "годин"),
    ("Пішохід", "йде", "йде", "м/хв", "м", "хв", "хвилин"),
    ("Плавець", "пливе", "пливе", "м/хв", "м", "хв", "хвилин"),
    ("Бігун", "біжить", "біжить", "м/с", "м", "с", "секунд"),
]
PAIRS = [("два велосипедисти", "виїхали", "км/год", "км", "год"), ("два автобуси", "виїхали", "км/год", "км", "год"),
         ("два катери", "вирушили", "км/год", "км", "год"), ("два потяги", "вирушили", "км/год", "км", "год"),
         ("два пішоходи", "вийшли", "м/хв", "м", "хв"), ("два бігуни", "побігли", "м/с", "м", "с")]


def g_motion(r):
    t = r.randrange(4)
    if t == 3:
        who, verb, vu, du, tu = r.choice(PAIRS)
        v1, v2, tt = r.randint(5, 90), r.randint(5, 90), r.randint(2, 9)
        return (f"Назустріч одне одному одночасно {verb} {who}. Швидкість першого {v1} {vu}, швидкість другого {v2} {vu}. "
                f"Вони зустрілися через {tt} {tu}. Яка була початкова відстань між ними, у {du}?"), F((v1 + v2) * tt)
    who, verb, _, vu, du, tu, tgen = r.choice(MOVERS)
    v, tt = r.randint(4, 95), r.randint(2, 12)
    if who == "Літак":
        v = r.randint(300, 900)
    if t == 0:
        return f"{who} {verb} зі сталою швидкістю {v} {vu}. Яку відстань подолано за {tt} {tu}? Відповідь дай у {du}.", F(v * tt)
    if t == 1:
        return f"{who} {verb} рівномірно й долає {v * tt} {du} за {tt} {tu}. Знайди швидкість руху в {vu}.", F(v)
    return f"{who} {verb} зі сталою швидкістю {v} {vu}. Весь шлях становить {v * tt} {du}. Скільки {tgen} триває рух?", F(tt)


# --------------------------------------------------------------------------- word problems

N_APPLE = ("яблуко", "яблука", "яблук")
N_CHAIR = ("стілець", "стільці", "стільців")
N_BOOK = ("книжка", "книжки", "книжок")
N_NOTE = ("зошит", "зошити", "зошитів")
N_PENCIL = ("олівець", "олівці", "олівців")
N_SHEET = ("аркуш", "аркуші", "аркушів")
N_CARD = ("листівка", "листівки", "листівок")
N_TREE = ("дерево", "дерева", "дерев")
N_BIKE = ("велосипед", "велосипеди", "велосипедів")
N_BASKET = ("кошик", "кошики", "кошиків")
N_ROW = ("ряд", "ряди", "рядів")
N_BOX = ("ящик", "ящики", "ящиків")
N_PACK = ("пакет", "пакети", "пакетів")
N_DAY = ("день", "дні", "днів")
N_TICKET = ("квиток", "квитки", "квитків")
N_CAN = ("бідон", "бідони", "бідонів")
N_TABLE = ("стіл", "столи", "столів")
N_SHELF = ("полиця", "полиці", "полиць")
N_BALL = ("м'яч", "м'ячі", "м'ячів")


def q(n, forms):
    return f"{n} {plural(n, *forms)}"


def g_word1(r):
    a, b = r.randint(100, 900), r.randint(20, 600)
    hi, lo = max(a, b), min(a, b)
    k, m = r.randint(2, 12), r.randint(2, 30)
    t = r.randrange(16)
    if t == 0:
        return f"Порівну розклали {q(k * m, N_APPLE)} у {q(k, N_BASKET)}. Скільки яблук у кожному кошику?", F(m)
    if t == 1:
        x, y = r.randint(10, 60), r.randint(5, 59)
        x, y = max(x, y) + 1, min(x, y)
        return f"Першою дорогою до школи йти {x} хв, а другою дорогою йти {y} хв. На скільки хвилин перша дорога довша?", F(x - y)
    if t == 2:
        return f"У залі порівну розставили {q(k * m, N_CHAIR)} у {q(k, N_ROW)}. Скільки стільців у кожному ряду?", F(m)
    if t == 3:
        return f"Стрічку завдовжки {k * m} м розрізали на однакові відрізки по {k} м. Скільки відрізків вийшло?", F(m)
    if t == 4:
        return f"Щоб наповнити бак на {k * m} л, носять воду відром на {k} л. Скільки відер води потрібно?", F(m)
    if t == 5:
        return f"У першому залі музею є {q(a, N_CARD)}, а в другому залі є {q(b, N_CARD)}. Скільки листівок у двох залах разом?", F(a + b)
    if t == 6:
        return f"Один пакет містить {q(m, N_APPLE)}. Придбали {q(k, N_PACK)}. Скільки яблук придбали?", F(m * k)
    if t == 7:
        return f"У пачці було {q(hi, N_SHEET)}. Для малювання використали {q(lo, N_SHEET)}. Скільки аркушів залишилося?", F(hi - lo)
    if t == 8:
        return f"Довжина першої стежки {hi} м, а довжина другої стежки {lo} м. На скільки метрів перша стежка довша?", F(hi - lo)
    if t == 9:
        return f"Один зошит коштує {m} грн. Скільки гривень треба заплатити за {q(k, N_NOTE)}?", F(m * k)
    if t == 10:
        return f"Маса першого вантажу {hi} кг, а маса другого вантажу {lo} кг. На скільки кілограмів перший вантаж важчий?", F(hi - lo)
    if t == 11:
        return f"Туристична група щодня проходить {m} км. Скільки кілометрів вона пройде за {q(k, N_DAY)}?", F(m * k)
    if t == 12:
        return f"Заплатили {k * m} грн за {q(k, N_NOTE)}, усі зошити однакові. Скільки гривень коштує один зошит?", F(m)
    if t == 13:
        return f"На складі було {q(a, N_CHAIR)}, а потім привезли ще {q(b, N_CHAIR)}. Скільки стільців стало на складі?", F(a + b)
    if t == 14:
        return f"У першій цистерні {hi} л води, а в другій цистерні {lo} л. На скільки літрів у другій цистерні менше води?", F(hi - lo)
    return f"На першій полиці шкільної бібліотеки є {q(a, N_BOOK)}, а на другій є {q(b, N_BOOK)}. Скільки книжок на двох полицях разом?", F(a + b)


def g_word2(r):
    t = r.randrange(14)
    k, m = r.randint(2, 12), r.randint(5, 40)
    if t == 0:
        a = r.randint(20, 200)
        b = k * r.randint(5, 60) - a % k
        b = b if b > 0 else b + k * 10
        tot = a + b
        if tot % k:
            b += k - tot % k
        return f"У двох бочках було {a} л і {b} л соку. Увесь сік порівну розлили у {q(k, N_CAN)}. Скільки літрів соку у кожному бідоні?", F((a + b) // k)
    if t == 1:
        L = r.randint(400, 999)
        x, y = r.randint(50, L // 2), r.randint(20, L // 3)
        return f"Довжина стрічки {L} см. Спершу відрізали {x} см, а потім ще {y} см. Скільки сантиметрів стрічки лишилося?", F(L - x - y)
    if t == 2:
        a, b = r.randint(100, 500), r.randint(20, 200)
        c = r.randint(10, a + b - 1)
        return f"У мішку було {a} кг борошна. Додали ще {b} кг, а потім використали {c} кг. Скільки кілограмів борошна лишилося?", F(a + b - c)
    if t == 3:
        per = r.randint(5, 40)
        tot = k * per
        a = r.randint(1, tot - 1)
        return f"Першого дня зібрали {a} кг яблук, другого дня зібрали {tot - a} кг. Усі яблука порівну розклали у {q(k, N_BOX)}. Скільки кілограмів яблук у кожному ящику?", F(per)
    if t == 4:
        e = r.randint(3, 60)
        return f"На складі є {q(k, N_BOX)}. У кожному ящику є {q(m, N_NOTE)}, а ще є {q(e, N_NOTE)} просто на полиці. Скільки всього зошитів на складі?", F(k * m + e)
    if t == 5:
        a, b = r.randint(100, 600), r.randint(20, 300)
        c = r.randint(10, a + b - 1)
        return f"У шкільному магазині було {q(a, N_NOTE)}. Привезли ще {q(b, N_NOTE)}, а потім продали {q(c, N_NOTE)}. Скільки зошитів стало в магазині?", F(a + b - c)
    if t == 6:
        e = r.randint(3, 60)
        return f"Купили {q(k, N_PACK)}. У кожному пакеті є {q(m, N_APPLE)}, а ще окремо є {q(e, N_APPLE)}. Скільки всього яблук?", F(k * m + e)
    if t == 7:
        per, e = r.randint(2, 8), r.randint(2, 30)
        return (f"У їдальні є {q(k, N_TABLE)}. Біля кожного столу є {q(per, N_CHAIR)}, а ще є {q(e, N_CHAIR)} окремо "
                f"біля стіни. Скільки всього стільців у їдальні?"), F(k * per + e)
    if t == 8:
        a, b = r.randint(20, 200), r.randint(5, 100)
        c = r.randint(1, a + b - 1)
        return f"На стоянці було {q(a, N_BIKE)}. Приїхало ще {q(b, N_BIKE)}, а {q(c, N_BIKE)} поїхало. Скільки велосипедів на стоянці тепер?", F(a + b - c)
    if t == 9:
        a = r.randint(300, 999)
        x, y = r.randint(50, a // 2), r.randint(10, a // 3)
        return f"У баку було {a} л води. Уранці використали {x} л, а ввечері ще {y} л. Скільки літрів води лишилося?", F(a - x - y)
    if t == 10:
        n1, p1, n2, p2 = r.randint(2, 20), r.randint(5, 60), r.randint(2, 20), r.randint(3, 30)
        return f"Купили {q(n1, N_NOTE)} по {p1} грн кожен і {q(n2, N_PENCIL)} по {p2} грн кожен. Скільки гривень заплатили за всю покупку?", F(n1 * p1 + n2 * p2)
    if t == 11:
        tot = k * m
        c = r.randint(1, tot - 1)
        return f"У магазин привезли {q(k, N_BOX)}, у кожному ящику є {q(m, N_APPLE)}. За день продали {q(c, N_APPLE)}. Скільки яблук залишилося?", F(tot - c)
    if t == 12:
        t1, v1, t2, v2 = r.randint(2, 8), r.randint(3, 6), r.randint(2, 8), r.randint(3, 6)
        return f"Туристи в перший день йшли {t1} год зі швидкістю {v1} км/год, а в другий день {t2} год зі швидкістю {v2} км/год. Скільки кілометрів вони пройшли за два дні?", F(t1 * v1 + t2 * v2)
    n1, p1, n2, p2 = r.randint(5, 60), r.randint(20, 150), r.randint(5, 60), r.randint(40, 250)
    return f"Продали {q(n1, N_TICKET)} для дітей по {p1} грн і {q(n2, N_TICKET)} для дорослих по {p2} грн. Скільки гривень виручили?", F(n1 * p1 + n2 * p2)


GENERATORS = {
    "N-ADD-MULTI": g_add, "N-SUB-MULTI": g_sub, "N-MUL-MULTI": g_mul, "N-DIV-MULTI": g_div,
    "N-DIVREM": g_divrem, "N-DIVTEST": g_divtest, "N-GCD": g_gcd, "N-LCM": g_lcm, "N-ORDER": g_order,
    "N-POWER": g_power, "N-ROUND": g_round, "EQ-ADD-SUB": g_eq_add, "EQ-MUL": g_eq_mul,
    "F-MIXED": g_mixed, "F-REDUCE": g_reduce, "D-ADD": g_dadd, "D-SUB": g_dsub, "D-MUL10": g_dmul10,
    "P-PCT": g_pct, "U-LEN": g_len, "U-MASS": g_mass, "U-TIME": g_time, "G-AREA": g_area,
    "G-PERIM": g_perim, "G-VOL": g_vol, "AVG": g_avg, "MOTION": g_motion, "WORD-1": g_word1,
    "WORD-2": g_word2,
}


def generate(per_skill: int = 150, seed: int = 2026, exclude: set[str] | None = None, titles: dict | None = None):
    """Returns a list of dicts with id, skill, skill_title, statement, answer (canonical). Deduplicated."""
    r = random.Random(seed)
    exclude = exclude or set()
    seen, rows = set(), []
    for skill, gen in GENERATORS.items():
        made, tries = 0, 0
        while made < per_skill and tries < per_skill * 50:
            tries += 1
            st, v = gen(r)
            if st in seen or st in exclude:
                continue
            seen.add(st)
            rows.append({"id": f"syn{len(rows):05d}", "skill": skill, "skill_title": (titles or {}).get(skill, ""),
                         "statement": st, "answer": canonical(v, st)})
            made += 1
    return rows
