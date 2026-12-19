"""Datasets for both transformer experiments.

1. `load_lm_corpus`  — char-level language modelling corpus (tiny Shakespeare).
2. `build_pairs`    — rule-generated EN->AR bilingual pairs: dates, weekdays,
   months, numerals and common phrases. The rules are transparent, the
   mapping is deterministic, and the splits are disjoint by construction.
"""
from __future__ import annotations

import random
from pathlib import Path

ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

WEEKDAYS = {
    "monday": "الإثنين", "tuesday": "الثلاثاء", "wednesday": "الأربعاء",
    "thursday": "الخميس", "friday": "الجمعة", "saturday": "السبت",
    "sunday": "الأحد",
}
MONTHS = {
    "january": "يناير", "february": "فبراير", "march": "مارس",
    "april": "أبريل", "may": "مايو", "june": "يونيو",
    "july": "يوليو", "august": "أغسطس", "september": "سبتمبر",
    "october": "أكتوبر", "november": "نوفمبر", "december": "ديسمبر",
}
PHRASES = [
    ("good morning", "صباح الخير"),
    ("good evening", "مساء الخير"),
    ("good night", "تصبح على خير"),
    ("thank you", "شكرا لك"),
    ("welcome", "أهلا وسهلا"),
    ("how are you", "كيف حالك"),
    ("i am fine", "أنا بخير"),
    ("good luck", "حظا سعيدا"),
    ("excuse me", "على إذنك"),
    ("no problem", "لا مشكلة"),
    ("of course", "بالطبع"),
    ("i love you", "أحبك"),
    ("long time no see", "زمان لم أرك"),
    ("see you later", "أراك لاحقا"),
    ("take care", "اعتن بنفسك"),
    ("congratulations", "تهانينا"),
    ("well done", "أحسنت"),
    ("my friend", "صديقي"),
    ("good job", "عمل رائع"),
    ("have a nice day", "نهارك سعيد"),
    ("artificial intelligence", "الذكاء الاصطناعي"),
    ("machine learning", "تعلم الآلة"),
    ("deep learning", "التعلم العميق"),
    ("computer vision", "الرؤية الحاسوبية"),
    ("natural language processing", "معالجة اللغة الطبيعية"),
    ("neural network", "شبكة عصبية"),
    ("data science", "علم البيانات"),
    ("software engineering", "هندسة البرمجيات"),
    ("cairo university", "جامعة القاهرة"),
    ("al azhar university", "جامعة الأزهر"),
    ("goodbye", "إلى اللقاء"),
    ("please", "من فضلك"),
    ("i am sorry", "أنا آسف"),
    ("very good", "جيد جدا"),
    ("too much", "كثير جدا"),
    ("a little", "قليلا"),
]
TEMPLATE_PAIRS = [
    ("meeting on {day}", "اجتماع يوم {ar}"),
    ("flight on {day}", "رحلة يوم {ar}"),
    ("exam in {month}", "امتحان في {ar}"),
    ("holiday in {month}", "إجازة في {ar}"),
    ("i was born in {month}", "ولدت في {ar}"),
]

ONES = ["", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة",
        "ثمانية", "تسعة", "عشرة", "أحد عشر", "اثنا عشر", "ثلاثة عشر",
        "أربعة عشر", "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر",
        "تسعة عشر"]
TENS = ["", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون",
        "سبعون", "ثمانون", "تسعون"]
HUNDREDS = ["", "مائة", "مئتان", "ثلاثمائة", "أربعمائة", "خمسمائة",
            "ستمائة", "سبعمائة", "ثمانمائة", "تسعمائة"]


def arabic_number_words(n: int) -> str:
    """Arabic words for 1..999 (e.g. 142 -> 'مائة واثنان وأربعون')."""
    if not 1 <= n <= 999:
        raise ValueError(n)
    parts = []
    h, rest = divmod(n, 100)
    t, o = divmod(rest, 10)
    if h:
        parts.append(HUNDREDS[h])
    if rest >= 20:
        parts.append(f"{ONES[o]} و{TENS[t]}" if o else TENS[t])
    elif rest:
        parts.append(ONES[rest])
    return " و".join(parts)


def load_lm_corpus(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _make_pairs(rng: random.Random) -> list:
    pairs: list = list(PHRASES)
    for _ in range(400):  # dates
        d, m, y = rng.randint(1, 28), rng.choice(list(MONTHS)), rng.randint(1950, 2029)
        pairs.append((f"{d} {m} {y}",
                      f"{str(d).translate(ARABIC_DIGITS)} {MONTHS[m]} {str(y).translate(ARABIC_DIGITS)}"))
    for _ in range(800):  # numbers as words
        n = rng.randint(1, 999)
        pairs.append((str(n), arabic_number_words(n)))
    for en, ar in WEEKDAYS.items():
        pairs.append((en, ar))
        pairs.append((f"day {en}", f"يوم {ar}"))
        pairs.append((f"every {en}", f"كل {ar}"))
    for en, ar in MONTHS.items():
        pairs.append((en, ar))
        pairs.append((f"month {en}", f"شهر {ar}"))
    for _ in range(400):  # templated phrases
        tpl = rng.choice(TEMPLATE_PAIRS)
        if "{day}" in tpl[0]:
            k = rng.choice(list(WEEKDAYS))
            pairs.append((tpl[0].format(day=k), tpl[1].format(ar=WEEKDAYS[k])))
        else:
            k = rng.choice(list(MONTHS))
            pairs.append((tpl[0].format(month=k), tpl[1].format(ar=MONTHS[k])))
    # de-duplicate and shuffle
    return sorted(set(pairs))


def build_pairs(seed: int = 42):
    """Return (train, val, test) pair lists, disjoint by construction."""
    rng = random.Random(seed)
    pairs = _make_pairs(rng)
    rng.shuffle(pairs)
    n = len(pairs)
    n_val = int(n * 0.1)
    n_test = int(n * 0.1)
    return pairs[: n - n_val - n_test], pairs[n - n_val - n_test: n - n_test], pairs[n - n_test:]
