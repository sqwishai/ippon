"""The values d1 reads out of a state (adapters/d1_typed.py), as Liquid's code parses them (its parsing.py), checked
against it: a number's written magnitude and a date's ISO form, strictly. No arithmetic, no unit conversion and no
date part made up: a span that does not settle one value reads as None.

- A number sets its currency, sign and percent sign apart, applies a scale word (thousand, million, lakh, ...) or an
  attached k/M/B (only beside money or a counted quantity), and reads its decimal mark from the first evidence that
  has one: its own currency, the state's other numbers, the state's currencies, a declared locale. A group mark must
  group in complete threes (or in India's lakh grouping beside a rupee); a lone "1,250" with no evidence is unsettled.
- A date is ISO, numeric (day or month first as the state declares, or as its other unambiguous dates show; a
  two-digit year only when the state's complete dates agree on one century), East Asian (2026年10月20日), or written
  with a month's name in English, French, German, Spanish, Italian, Portuguese, Dutch, Swedish, Polish or Russian. A
  time written with it is kept.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import unicodedata
from decimal import Decimal

# Month names (accents folded; Polish and Russian in the genitive a date takes), one line a month.
MONTH_NAMES = (
    "january janvier januar enero gennaio janeiro januari stycznia styczen января",
    "february fevrier februar febrero febbraio fevereiro februari lutego luty февраля",
    "march mars marz marzo marco maart marca марта",
    "april avril abril aprile kwietnia kwiecien апреля",
    "may mai mayo maggio maio mei maj maja мая",
    "june juin juni junio giugno junho czerwca czerwiec июня",
    "july juillet juli julio luglio julho lipca lipiec июля",
    "august aout agosto augustus augusti sierpnia sierpien августа",
    "september septembre septiembre settembre setembro wrzesnia wrzesien сентября",
    "october octobre oktober octubre ottobre outubro pazdziernika pazdziernik октября",
    "november novembre noviembre novembro listopada listopad ноября",
    "december decembre dezember diciembre dicembre dezembro grudnia grudzien декабря",
)


def _months() -> dict[str, int]:
    """Each month name, and each three-letter abbreviation that names one month only, with four common ones."""
    months = {name: month for month, names in enumerate(MONTH_NAMES, 1) for name in names.split()}
    short: dict[str, set[int]] = {}
    for name, month in months.items():
        short.setdefault(name[:3], set()).add(month)
    months |= {name: min(found) for name, found in short.items() if len(found) == 1}
    return months | {"janv": 1, "fevr": 2, "juil": 7, "sept": 9}


MONTHS = _months()
WEEKDAY_NAMES = """
    monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun
    lundi mardi mercredi jeudi vendredi samedi dimanche montag dienstag mittwoch donnerstag freitag samstag sonntag
    lunes martes miercoles jueves viernes sabado domingo lunedi martedi mercoledi giovedi venerdi sabato domenica
    segunda terca quarta quinta sexta"""
WEEKDAYS = frozenset(WEEKDAY_NAMES.split())
EAST_ASIAN_DATE = re.compile(r"(\d{4})\s*[年년]\s*(\d{1,2})\s*[月월]\s*(\d{1,2})\s*[日일]")
NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,4})([/.-])(\d{1,2})\2(\d{2,4})(?!\d)")
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
WORD_DATE = re.compile(  # in folded text: 20 octobre 2026, October 20, 2026
    rf"\b(?:\d{{1,2}}\w*[ .]+(?:de\s+)?(?:{_MONTH})[ ,.]+(?:de\s+)?\d{{4}}"
    rf"|(?:{_MONTH})[ .]+\d{{1,2}}\w*[ ,.]+\d{{4}})\b"
)
TIMED = re.compile(r"(.+?)[T\s]+(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)")

# Currencies by the decimal mark their amounts take: "" for none (whole units), None for both in use.
CURRENCIES: dict[str | None, tuple[str, ...]] = {
    ".": (
        "$",
        "£",
        "₹",
        "USD",
        "GBP",
        "CAD",
        "AUD",
        "NZD",
        "INR",
        "Rs.",
        "Rs",
        "MXN",
        "CNY",
        "RMB",
        "元",
        "HKD",
        "SGD",
    ),
    ",": ("R$", "BRL", "₽", "RUB", "zł", "PLN", "kr", "SEK", "NOK", "DKK", "₺", "TRY"),
    "": ("¥", "￥", "円", "₩", "₫", "Rp.", "Rp", "IDR", "JPY", "KRW", "VND", "CLP"),
    None: ("€", "EUR", "CHF"),
}
NAMED = {c.casefold(): c for marked in CURRENCIES.values() for c in marked}
MARK = {c.casefold(): mark for mark, marked in CURRENCIES.items() for c in marked}
CURRENCY = (
    "(?i:"
    + "|".join(
        rf"\b{re.escape(c)}(?![a-z])" if c[0].isascii() and c[0].isalpha() else re.escape(c)
        for c in sorted(NAMED.values(), key=len, reverse=True)
    )
    + ")"
)
# Scale words, apart or attached; German "Billion" (10^12) is left out.
SCALES = {
    **dict.fromkeys(("thousand", "mil", "tausend", "тыс", "千"), 10**3),
    **dict.fromkeys(("万", "萬"), 10**4),
    **dict.fromkeys(("lakh", "lakhs"), 10**5),
    **dict.fromkeys(("crore", "crores"), 10**7),
    **dict.fromkeys(
        ("million", "millions", "mio", "mln", "millón", "millones", "milhão", "milhões", "milione", "milioni", "млн"),
        10**6,
    ),
    **dict.fromkeys(("亿", "億"), 10**8),
    **dict.fromkeys(
        (
            "billion",
            "billions",
            "milliard",
            "milliards",
            "milliarde",
            "milliarden",
            "mrd",
            "miliardo",
            "miliardi",
            "млрд",
        ),
        10**9,
    ),
    "trillion": 10**12,
}
SCALE = re.compile(r"\s*(" + "|".join(sorted(map(re.escape, SCALES), key=len, reverse=True)) + r")\.?$", re.I)
ATTACHED = re.compile(r"(?<=\d)(k|m|bn|b)$", re.I)  # 5k, 2M, 1.5bn: a magnitude only beside money or a count
ATTACHED_SCALES = {"k": 10**3, "m": 10**6, "b": 10**9, "bn": 10**9}
COUNTED = re.compile(
    r"\b(?:money|price|invoice|revenue|cost|count|quantity|population|people|items|units|users|downloads)\b", re.I
)
GROUPED = re.compile(r"(?<![\d.,])\d{1,3}(?:([,. \u00a0\u202f'\u2019])\d{3})+(?!\1)([.,])\d+(?![\d.,])")  # 1 234,50
SHORT = re.compile(r"(?<![\d.,])\d+([.,])\d{1,2}(?![\d.,])")  # 12,50: a decimal, never a group
REPEATED = re.compile(r"(?<![\d.,])\d{1,3}(?:([.,])\d{3}){2,}(?![\d.,])")  # 1.234.567: a group, never a decimal
LOCALE = re.compile(
    r'\b(?:locale|language|lang)["\']?\s*[=:]\s*["\']?(en|fr|de|es|it|pt|nl|pl|ru|sv|ja|zh|ko)(?:[-_][a-z]{2})?\b'
)
RUPEES = re.compile(r"₹|\bINR\b|\bRs\b|lakh|crore", re.I)

# A declared numeric date format: English, French (jj/mm/aaaa), German (tt.mm.jjjj), Spanish or Italian (gg/mm/aaaa).
_DAY = r"(?:dd?|jj?|tt?|gg?|day|jour|tag|dia|giorno)"
_MONTH_FIELD = r"(?:mm?|month|mois|monat|mes|mese)"
_YEAR = r"(?:yy(?:yy)?|aa(?:aa)?|jj(?:jj)?|year|annee|jahr|ano|anno)"
DATE_FORMATS = (
    (re.compile(rf"\b{_DAY}\s*[/.-]\s*{_MONTH_FIELD}\s*[/.-]\s*{_YEAR}\b"), "dmy"),
    (re.compile(rf"\b{_MONTH_FIELD}\s*[/.-]\s*{_DAY}\s*[/.-]\s*{_YEAR}\b"), "mdy"),
)
DATE_LOCALE = re.compile(
    r'\b(?:locale|language|lang|langue|sprache|idioma|lingua)["\']?\s*[=:]\s*["\']?'
    r"(en(?:[-_](?:us|gb|au|ca))?|fr(?:[-_]fr)?|de(?:[-_]de)?|es(?:[-_]es)?|it(?:[-_]it)?)\b"
)


def agreed(found: set[str]) -> str | None:
    """The one value the evidence agrees on: None when there is none or it disagrees."""
    return next(iter(found)) if len(found) == 1 else None


def written_unit(text: str) -> str | None:
    """The unit a number's text writes: "%", or its one currency marker as written (a sign stays a sign)."""
    if text.rstrip().endswith("%"):
        return "%"
    markers = re.findall(CURRENCY, text)
    return NAMED[markers[0].casefold()] if len(markers) == 1 else None


def currency_marks(text: str) -> set[str]:
    """The decimal marks of the currencies `text` writes ("" for whole units), leaving out those of both."""
    return {mark for c in re.findall(CURRENCY, text) if (mark := MARK[c.casefold()]) is not None}


def decimal_mark(written: str, context: str) -> str | None:
    """The decimal mark ("" when amounts have none) from the first evidence that has any: the span's own currency,
    the state's other numbers, the state's currencies, a declared locale. A markup declaration's numbers
    (`<?xml version="1.0"?>`) are not the state's."""
    context = re.sub(r"<\?[^>]*\?>", "", context)
    numbers = {m[2] for m in GROUPED.finditer(context)} | {m[1] for m in SHORT.finditer(context)}
    numbers |= {"," if m[1] == "." else "." for m in REPEATED.finditer(context)}
    locales = {"." if lang in ("en", "ja", "zh", "ko") else "," for lang in LOCALE.findall(context.casefold())}
    for marks in (currency_marks(written), numbers, currency_marks(context), locales):
        if marks:
            return agreed(marks)
    return None


def number(text: str, context: str = "", unit: str | None = None) -> int | float | None:
    """The magnitude `text` writes, percent points included, in `context` (the state's text); `unit`, the question's,
    counts as the state's currency when it is one."""
    if unit and re.fullmatch(CURRENCY, unit.strip()):
        context += f"\n{unit}"
    written = text
    text = text.strip().replace("\u2212", "-").replace("\u00a0", " ").replace("\u202f", " ")
    text = text.removesuffix("%").rstrip()
    negative = text.startswith("(") and text.endswith(")")  # (12.50): accounting's negative
    if negative:
        text = text[1:-1].strip()
    sign = currency = None
    for _ in range(2):  # a currency and a sign, in either order
        if currency is None and (m := re.fullmatch(rf"({CURRENCY})\s*(.*)|(.*?)\s*({CURRENCY})", text)):
            currency, text = m[1] or m[4], (m[2] if m[1] else m[3]).strip()
        if sign is None and text[:1] in ("-", "+"):
            sign, text = text[0], text[1:].strip()
    if negative and sign:
        return None
    scale = 1
    if word := SCALE.search(text):
        scale, text = (0 if word[1] == "Billion" else SCALES[word[1].lower()]), text[: word.start()]
    elif attached := ATTACHED.search(text):
        if not (re.search(CURRENCY, f"{written}\n{context}") or COUNTED.search(context)):
            return None
        scale, text = ATTACHED_SCALES[attached[1].lower()], text[: attached.start()]
    plain = digits(text, written, context)
    if plain is None or not scale:
        return None
    value = Decimal(("-" if negative else sign or "") + plain) * scale
    if value == value.to_integral_value():
        return int(value)
    out = float(value)
    return out if math.isfinite(out) else None


def digits(text: str, written: str, context: str) -> str | None:
    """`text`'s number as digits and a point: its decimal mark from the evidence, any other mark grouping complete
    threes (or India's lakhs beside a rupee)."""
    if not re.fullmatch(r"\d[\d., '\u2019]*", text):
        return None
    if re.search(r"[ '\u2019]", text):  # a space or an apostrophe only groups
        grouped = re.fullmatch(r"(\d{1,3}(?:[ '\u2019]\d{3})+)([.,]\d+)?", text)
        if grouped is None:
            return None
        return digits(re.sub(r"[ '\u2019]", "", grouped[1]) + (grouped[2] or ""), written, context)
    if re.fullmatch(r"\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?", text) and RUPEES.search(f"{written}\n{context}"):
        return text.replace(",", "")
    if "." in text and "," in text:
        point, group = (".", ",") if text.rfind(".") > text.rfind(",") else (",", ".")
        if not re.fullmatch(rf"\d{{1,3}}(?:{re.escape(group)}\d{{3}})+{re.escape(point)}\d+", text):
            return None
        return text.replace(group, "").replace(point, ".")
    if "." not in text and "," not in text:
        return text
    mark = "." if "." in text else ","
    parts = text.split(mark)
    if not all(parts):
        return None
    decimal = decimal_mark(written, context)
    if len(parts) > 2 or (decimal is not None and decimal != mark):  # the mark groups: complete threes
        whole = 1 <= len(parts[0]) <= 3 and all(len(p) == 3 for p in parts[1:])
        return "".join(parts) if whole else None
    if decimal is None and len(parts[1]) == 3 and len(parts[0]) <= 3:  # 1,250: a group or a decimal, unsettled
        return None
    return ".".join(parts)


def fold(text: str) -> str:
    """`text` case-folded, its accents dropped."""
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))


def date_order(context: str, folded: str) -> str | None:
    """Whether the state's numeric dates are day first ("dmy") or month first ("mdy"): a declared format or locale
    first, then its other unambiguous dates; None when unsettled."""
    declared = {order for pattern, order in DATE_FORMATS if pattern.search(folded)}
    if declared:
        return agreed(declared)
    locales = DATE_LOCALE.findall(folded)
    if locales:
        return agreed({"mdy" if locale.replace("_", "-") in ("en", "en-us") else "dmy" for locale in locales})
    orders = set()
    for m in NUMERIC_DATE.finditer(context):
        a, b, year = int(m[1]), int(m[3]), int(m[4])
        if len(m[4]) != 4 or not (1 <= a <= 31 and 1 <= b <= 31) or (a > 12) == (b > 12):
            continue
        for day, month, order in ((a, b, "dmy"), (b, a, "mdy")):
            if valid(year, month, day):
                orders.add(order)
    return agreed(orders)


def valid(year: int, month: int, day: int) -> str | None:
    """The ISO date, or None when there is no such day."""
    try:
        return dt.date(year, month, day).isoformat()
    except ValueError:
        return None


def date(text: str, context: str = "") -> str | None:
    """The ISO date (or date and time) `text` writes, in `context` (the state's text); None when it writes none or
    leaves its order unsettled."""
    folded = fold(context)
    return _date(text, context, folded, date_order(context, folded))[0]


def _date(text: str, context: str, folded: str, order: str | None) -> tuple[str | None, bool]:
    """The ISO value, and whether the text was ambiguous (a numeric date its order leaves two days)."""
    text = text.strip()
    if not text:
        return None, False
    if timed := TIMED.fullmatch(text):  # a time and zone as written, none made up
        day, ambiguous = _date(timed[1], context, folded, order)
        if day is None:
            return None, ambiguous
        clock = "0" + timed[2] if timed[2][1] == ":" else timed[2]
        try:
            return dt.datetime.fromisoformat(f"{day}T{clock}").isoformat(), False
        except ValueError:
            return None, False
    if numeric := NUMERIC_DATE.fullmatch(text):
        a, b, c = int(numeric[1]), int(numeric[3]), int(numeric[4])
        if len(numeric[1]) == 4:
            candidates = [(a, b, c)]
        elif len(numeric[4]) == 4:
            candidates = orders(c, a, b, order)
        elif len(numeric[4]) == 2:  # the century, when the state's complete dates agree on one
            century = agreed({str(int(value[:4]) // 100 * 100) for value in complete_dates(context, folded, order)})
            if century is None:
                return None, False
            candidates = orders(int(century) + c, a, b, order)
        else:
            return None, False
        found = {value for y, m, d in candidates if (value := valid(y, m, d)) is not None}
        if len(found) > 1:
            return None, True
        return next(iter(found), None), False
    if east := EAST_ASIAN_DATE.fullmatch(text):
        return valid(*map(int, east.groups())), False
    words = fold(text)
    words = re.sub(r"(?<=\d)(?:st|nd|rd|th|er)\b", "", words)
    words = re.sub(r"(?<=\d)\.?(?:o|a|°)\b", "", words)
    words = re.sub(r"\b(?:de|of|the|le|el|il|den)\b", " ", words)
    parts = re.sub(r"[,.]", " ", words).split()
    if parts and parts[0].removesuffix("-feira") in WEEKDAYS:  # Tue, 20 Oct 2026; segunda-feira, 20 de ...
        parts = parts[1:]
    if len(parts) != 3:
        return None, False
    if parts[0] in MONTHS:
        month, day, year = MONTHS[parts[0]], parts[1], parts[2]
    elif parts[1] in MONTHS:
        day, month, year = parts[0], MONTHS[parts[1]], parts[2]
    else:
        return None, False
    if not day.isdecimal() or not year.isdecimal() or len(year) != 4:
        return None, False
    return valid(int(year), month, int(day)), False


def orders(year: int, a: int, b: int, order: str | None) -> list[tuple[int, int, int]]:
    """(year, month, day) for a numeric date's `a` and `b`: day first, month first, or as `order` says."""
    day_first, month_first = (year, b, a), (year, a, b)
    return [day_first, month_first] if order is None else [day_first if order == "dmy" else month_first]


def complete_dates(context: str, folded: str, order: str | None) -> list[str]:
    """The state's dates written with a four-digit year that read as one date."""
    written = [m[0] for m in NUMERIC_DATE.finditer(context) if len(m[1]) == 4 or len(m[4]) == 4]
    written += [m[0] for m in WORD_DATE.finditer(folded)]
    out = []
    for text in written:
        value, ambiguous = _date(text, context, folded, order)
        if value is not None and not ambiguous:
            out.append(value)
    return out
