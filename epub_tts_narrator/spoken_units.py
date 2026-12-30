"""Units of measure and small fractions as they are said aloud."""

from __future__ import annotations

import re

_PREFIXES = {"p": "pico", "n": "nano", "µ": "micro", "m": "milli", "k": "kilo", "M": "mega", "G": "giga", "T": "tera"}
_BASES = {"Hz": ("hertz", "hertz"), "V": ("volt", "volts"), "A": ("ampere", "amperes"), "W": ("watt", "watts"),
          "Ω": ("ohm", "ohms"), "F": ("farad", "farads"), "H": ("henry", "henries"), "s": ("second", "seconds"),
          "m": ("meter", "meters"), "g": ("gram", "grams"), "Wh": ("watt hour", "watt hours"),
          "Ah": ("amp-hour", "amp-hours"), "S": ("siemens", "siemens")}
UNITS = {prefix + base: (_PREFIXES[prefix] + one, _PREFIXES[prefix] + many)
         for prefix in _PREFIXES for base, (one, many) in _BASES.items()}
UNITS.update(_BASES)
UNITS.update({
    "cm": ("centimeter", "centimeters"), "kΩ": ("kilohm", "kilohms"), "MΩ": ("megohm", "megohms"),
    "VAC": ("volt A C", "volts A C"), "VDC": ("volt D C", "volts D C"), "Vac": ("volt A C", "volts A C"),
    "Vdc": ("volt D C", "volts D C"),
    "dB": ("decibel", "decibels"), "dBm": ("d B m",) * 2, "dBi": ("d B i",) * 2, "dBd": ("d B d",) * 2,
    "dBW": ("d B W",) * 2, "dBc": ("d B c",) * 2, "°C": ("degree Celsius", "degrees Celsius"),
    "°F": ("degree Fahrenheit", "degrees Fahrenheit"), "°": ("degree", "degrees"), "%": ("percent",) * 2,
    "ft": ("foot", "feet"), "lb": ("pound", "pounds"), "lbs": ("pound", "pounds"), "oz": ("ounce", "ounces"),
    "mph": ("mile per hour", "miles per hour"), "wpm": ("word per minute", "words per minute"),
    "L": ("liter", "liters"), "mL": ("milliliter", "milliliters"), "ml": ("milliliter", "milliliters"),
    "kbps": ("kilobit per second", "kilobits per second"), "Mbps": ("megabit per second", "megabits per second"),
    "bit/s": ("bit per second", "bits per second"), "bits/s": ("bit per second", "bits per second"),
    "kbit/s": ("kilobit per second", "kilobits per second"), "Mbit/s": ("megabit per second", "megabits per second"),
    "bps": ("bit per second", "bits per second"), "h": ("hour", "hours"), "min": ("minute", "minutes"),
    "ppm": ("part per million", "parts per million"),
})
# Written with the ASCII letter too.
UNITS.update({"u" + unit[1:]: words for unit, words in list(UNITS.items()) if unit.startswith("µ")})
# Never read "pm" as picometers or "ms." as a title: these are ordinary words or names more often than units.
for _word in ("pm", "Tm", "TH", "mS", "Mm", "Gg", "TA", "PS", "nS", "Gm", "Tg", "Ts", "Ms", "pH", "us", "um"):
    UNITS.pop(_word, None)

# The fractions hambook-print names; every other one is "5 over 16".
_FRACTIONS = {2: ("half", "halves"), 3: ("third", "thirds"), 4: ("quarter", "quarters"), 8: ("eighth", "eighths")}
_COUNTS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split()


def is_one(value):
    return value is not None and re.fullmatch(r"[-+−]?1", str(value)) is not None


def unit_words(unit, value):
    """``unit`` in full: singular after 1, plural after any other number or on its own."""
    unit = unit.replace("μ", "µ")
    one, many = UNITS[unit]
    return one if is_one(value) else many


def long_decimal(number):
    """``0.000001`` as "0 point 0 zero 0 zero 0 one", hambook-print's way to keep a voice from losing count of the zeros."""
    whole, _, places = number.partition(".")
    if len(places) < 4 or "000" not in places:
        return number
    return f"{whole} point " + " ".join(("0" if index % 2 == 0 else "zero") if digit == "0" else _COUNTS[int(digit)]
                                        for index, digit in enumerate(places))


def ordinal_fraction(top, bottom):
    """``("three quarters", "4")`` for a proper fraction with an everyday name, else ``None``."""
    if not (str(top).isdigit() and str(bottom).isdigit()):
        return None
    a, b = int(top), int(bottom)
    if not 0 < a < b or b not in _FRACTIONS or a >= len(_COUNTS):
        return None
    return f"{_COUNTS[a]} {_FRACTIONS[b][0 if a == 1 else 1]}", str(b)
