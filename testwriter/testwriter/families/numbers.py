"""Families over numbers and the calendar: bases, durations, business days, week numbers, fractions, rounding to
an increment, number words, and splitting an amount."""

from __future__ import annotations

import datetime
import random

from ..core import Family, arity, is_int, is_int_list, is_str, src

DATE_RE = 'r"[0-9]{4}-[0-9]{2}-[0-9]{2}"'


def _random_date(rng: random.Random, lo: datetime.date, span: int) -> str:
    return (lo + datetime.timedelta(days=rng.randint(0, span))).isoformat()


class IntToBase(Family):
    name = "int_to_base"
    entry = "int_to_base"
    aliases = {
        "int_to_base": ["to_base", "format_in_base", "base_repr", "radix_string"],
        "width": ["min_width", "pad_to", "min_len"],
    }

    def sample_params(self, rng):
        neg = rng.choice(["raise", "sign", "sign"])
        return {
            "case": rng.choice(["lower", "upper"]),
            "neg": neg,
            "sign_counts": (rng.random() < 0.5) if neg == "sign" else False,
        }

    def signature(self, p):
        return "def int_to_base(n: int, base: int, width: int) -> str"

    def doc(self, p):
        letters = "'a' to 'z' (lowercase)" if p["case"] == "lower" else "'A' to 'Z' (uppercase)"
        ff = "ff" if p["case"] == "lower" else "FF"
        if p["neg"] == "raise":
            rule = (
                "Raise ValueError if `n` is negative. If the result has fewer than `width` characters, add '0' "
                "characters on its left until it has exactly `width`, so 5 in base 10 with `width` 3 is '005'."
            )
        elif p["sign_counts"]:
            rule = (
                "A negative `n` is written as '-' followed by the digits of its absolute value. If the result "
                "has fewer than `width` characters, add '0' characters between the '-' (if any) and the digits "
                "until it has exactly `width`: the '-' counts toward `width`, so -5 in base 10 with `width` 4 is "
                "'-005' and 5 is '0005'."
            )
        else:
            rule = (
                "A negative `n` is written as '-' followed by the digits of its absolute value. If there are "
                "fewer than `width` digits, add '0' characters on the left of the digits until there are exactly "
                "`width` digits; the '-' is then put in front and does not count toward `width`, so -5 in base "
                "10 with `width` 4 is '-0005' and 5 is '0005'."
            )
        return (
            f"Return the integer `n` written in base `base`. Digit values 0 to 9 are written '0' to '9' and "
            f"values 10 to 35 are the letters {letters}, so 255 in base 16 is '{ff}'. Zero is '0'. There is no "
            f"prefix such as '0x' and no leading zero other than those `width` adds. {rule} A result already "
            "`width` or more characters long is returned as it is, never cut. `width` is at most 64. Raise "
            "ValueError if `base` is not from 2 to 36 or `width` is negative."
        )

    def _digits(self, p):
        d = "0123456789abcdefghijklmnopqrstuvwxyz"
        return repr(d if p["case"] == "lower" else d.upper())

    def _check(self, p):
        return 'if n < 0:\n    raise ValueError("n must not be negative")' if p["neg"] == "raise" else "pass"

    def _pad(self, p):
        if p["neg"] == "raise":
            return 'out = "0" * (width - len(out)) + out'
        counted = "len(sign)" if p["sign_counts"] else "0"
        return f'sign = "-" if n < 0 else ""\nout = sign + "0" * (width - {counted} - len(out)) + out'

    LOOP = """
        for _ in range(64):
            out = digits[m % base] + out
            m //= base
            if m == 0:
                break
        """

    TEMPLATE = """
        def int_to_base(n, base, width):
            if not 2 <= base <= 36:
                raise ValueError("base must be from 2 to 36")
            if width < 0:
                raise ValueError("width must not be negative")
            @CHECK@
            digits = @DIGITS@
            m = abs(n)
            out = ""
            @LOOP@
            @PAD@
            return out
        """

    def _render(self, p, loop=None, pad=None, check=None):
        return src(
            self.TEMPLATE,
            CHECK=check or self._check(p),
            DIGITS=self._digits(p),
            LOOP=loop or self.LOOP,
            PAD=pad or self._pad(p),
        )

    def reference(self, p):
        return self._render(p)

    def variants(self, p):
        if p["neg"] == "raise":
            pad = "return text.zfill(width)"
        elif p["sign_counts"]:
            pad = 'return ("-" + text if n < 0 else text).zfill(width)'
        else:
            pad = 'text = text.zfill(width)\nreturn "-" + text if n < 0 else text'
        guard = 'if n < 0:\n    raise ValueError("negative")' if p["neg"] == "raise" else "pass"
        case = "ascii_lowercase" if p["case"] == "lower" else "ascii_uppercase"
        return [
            src(
                """
            import string

            def int_to_base(n, base, width):
                if base < 2 or base > 36 or width < 0:
                    raise ValueError("bad base or width")
                @GUARD@
                symbols = string.digits + string.@CASE@
                m = -n if n < 0 else n
                power = 1
                while power * base <= m:
                    power *= base
                text = ""
                while power >= 1:
                    text += symbols[m // power]
                    m %= power
                    power //= base
                @PAD@
            """,
                GUARD=guard,
                CASE=case,
                PAD=pad,
            )
        ]

    def misreadings(self, p):
        flip_case = dict(p, case="upper" if p["case"] == "lower" else "lower")
        zero_empty = """
            for _ in range(64):
                if m == 0:
                    break
                out = digits[m % base] + out
                m //= base
            """
        out = [("letter-case", self._render(flip_case)), ("zero-is-empty", self._render(p, loop=zero_empty))]
        if p["neg"] == "raise":
            out += [
                ("negative-signed", self._render(dict(p, neg="sign", sign_counts=True))),
                ("negative-as-abs", self._render(p, check="pass")),
                (
                    "width-is-exact",
                    self._render(p, pad='out = ("0" * (width - len(out)) + out)[-width:] if width else out'),
                ),
            ]
        else:
            out += [
                ("sign-width", self._render(dict(p, sign_counts=not p["sign_counts"]))),
                ("negative-raises", self._render(dict(p, neg="raise", sign_counts=False))),
                (
                    "zeros-before-sign",
                    self._render(
                        p, pad='sign = "-" if n < 0 else ""\nout = "0" * (width - len(sign) - len(out)) + sign + out'
                    ),
                ),
            ]
        return out

    def inputs(self, rng, p, n):
        out = [
            [0, 10, 0],
            [0, 2, 0],
            [0, 16, 1],
            [0, 16, 3],
            [255, 16, 0],
            [255, 16, 4],
            [-255, 16, 4],
            [-255, 16, 3],
            [-255, 16, 2],
            [-5, 10, 4],
            [5, 10, 4],
            [-5, 10, 2],
            [-5, 10, 1],
            [35, 36, 0],
            [36, 36, 0],
            [-36, 36, 3],
            [7, 2, 0],
            [8, 2, 6],
            [-1, 2, 8],
            [10, 1, 0],
            [10, 37, 0],
            [10, 0, 0],
            [-10, 36, 0],
            [10, 10, -1],
            [-10, 10, -1],
            [123, 10, 2],
            [4095, 16, 2],
            [-4095, 16, 5],
            [1000, 8, 6],
            [-7, 8, 0],
            [3054, 16, 0],
            [43981, 16, 6],
            [-43981, 16, 6],
            [11, 12, 3],
        ]
        while len(out) < n:
            k = rng.choice([1, 1, 2, 3, 4])
            value = rng.randint(0, 10**k)
            if rng.random() < 0.5:
                value = -value
            base = rng.choice([2, 8, 10, 16, 16, 16, 36, 3, 12, 20, rng.randint(-1, 40)])
            out.append([value, base, rng.choice([0, 0, 1, rng.randint(-1, 9)])])
        return out

    def valid(self, p, args):
        return arity(args, 3) and is_int(args[0]) and is_int(args[1]) and is_int(args[2], hi=64)


class FormatDuration(Family):
    name = "format_duration"
    entry = "format_duration"
    aliases = {"format_duration": ["humanize_seconds", "duration_text", "format_elapsed", "seconds_to_text"]}

    def sample_params(self, rng):
        return {
            "top": rng.choice(["h", "d"]),
            "zeros": rng.choice(["omit", "lead", "all"]),
            "sep": rng.choice([" ", ", ", ""]),
        }

    def signature(self, p):
        return "def format_duration(seconds: int) -> str"

    def doc(self, p):
        sep = p["sep"]

        def ex(*parts):
            return "'" + sep.join(parts) + "'"

        if p["top"] == "d":
            units = "days (d, 86400 seconds), hours (h, 3600 seconds), minutes (m, 60 seconds) and seconds (s)"
        else:
            units = (
                "hours (h, 3600 seconds), minutes (m, 60 seconds) and seconds (s); there is no larger unit, so "
                "the hour count may be 24 or more"
            )
        join = {" ": "a single space", ", ": "a comma and a space", "": "nothing between them"}[sep]
        if p["zeros"] == "omit":
            zeros = f"Units whose count is 0 are left out, so 3605 is {ex('1h', '5s')}; but 0 is written '0s'."
        elif p["zeros"] == "lead":
            zeros = (
                "Start at the largest unit whose count is not 0 and write every unit from there down to "
                f"seconds, zeros included, so 3600 is {ex('1h', '0m', '0s')} and 65 is {ex('1m', '5s')}; "
                "0 is written '0s'."
            )
        else:
            lead = ["0d", "0h"] if p["top"] == "d" else ["0h"]
            zeros = f"Every unit is always written, zeros included, so 65 is {ex(*lead, '1m', '5s')}."
        return (
            f"Write a duration of `seconds` seconds as text. The units, largest first, are {units}. Take as many "
            "of the largest unit as fit, then as many of the next unit as fit in what is left, and so on down "
            "to seconds. Each unit is written as its count in decimal followed directly by its letter, such as "
            f"'5m'. {zeros} The written units are joined, largest first, with {join}. Raise ValueError if "
            "`seconds` is negative."
        )

    def _units(self, p):
        return (
            '[(86400, "d"), (3600, "h"), (60, "m"), (1, "s")]'
            if p["top"] == "d"
            else '[(3600, "h"), (60, "m"), (1, "s")]'
        )

    def _pick(self, p, zeros=None):
        return {
            "omit": 'parts = [(count, label) for count, label in counts if count != 0] or [(0, "s")]',
            "lead": (
                "shown = [i for i, (count, _) in enumerate(counts) if count != 0]\n"
                "parts = counts[shown[0]:] if shown else counts[-1:]"
            ),
            "all": "parts = counts",
        }[zeros or p["zeros"]]

    TEMPLATE = """
        def format_duration(seconds):
            if seconds < 0:
                raise ValueError("seconds must not be negative")
            counts = []
            rest = seconds
            for size, label in @UNITS@:
                count, rest = divmod(rest, size)
                counts.append((count, label))
            @PICK@
            return @SEP@.join(str(count) + label for count, label in parts)
        """

    def _render(self, p, pick=None):
        return src(self.TEMPLATE, UNITS=self._units(p), PICK=pick or self._pick(p), SEP=repr(p["sep"]))

    def reference(self, p):
        return self._render(p)

    def variants(self, p):
        if p["top"] == "d":
            items = 'items = [(seconds // 86400, "d"), (seconds // 3600 % 24, "h"), (m, "m"), (s, "s")]'
        else:
            items = 'items = [(seconds // 3600, "h"), (m, "m"), (s, "s")]'
        show = {
            "omit": 'shown = [str(c) + u for c, u in items if c]\nif not shown:\n    shown = ["0s"]',
            "lead": (
                'shown = []\nfor c, u in items:\n    if c or shown or u == "s":\n        shown.append(str(c) + u)'
            ),
            "all": "shown = [str(c) + u for c, u in items]",
        }[p["zeros"]]
        return [
            src(
                """
            def format_duration(seconds):
                if not seconds >= 0:
                    raise ValueError("negative duration")
                s = seconds % 60
                m = seconds // 60 % 60
                @ITEMS@
                @SHOW@
                return @SEP@.join(shown)
            """,
                ITEMS=items,
                SHOW=show,
                SEP=repr(p["sep"]),
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        others = [z for z in ("omit", "lead", "all") if z != p["zeros"]]
        out = [("largest-unit", self._render(dict(p, top="d" if p["top"] == "h" else "h")))]
        out += [(f"zero-rule-{z}", self._render(p, pick=self._pick(p, z))) for z in others]
        if p["top"] == "h":
            out.append(
                ("hours-wrap-at-24", self._render(p, pick='counts[0] = (counts[0][0] % 24, "h")\n' + self._pick(p)))
            )
        else:
            out.append(("total-hours", self._render(p, pick='counts[1] = (seconds // 3600, "h")\n' + self._pick(p))))
        if p["zeros"] == "omit":
            out.append(
                (
                    "zero-is-empty",
                    self._render(p, pick="parts = [(count, label) for count, label in counts if count != 0]"),
                )
            )
        elif p["zeros"] == "lead":
            out.append(
                (
                    "drops-trailing-zeros",
                    self._render(
                        p,
                        pick=(
                            "shown = [i for i, (count, _) in enumerate(counts) if count != 0]\n"
                            "parts = counts[shown[0]:shown[-1] + 1] if shown else counts[-1:]"
                        ),
                    ),
                )
            )
        else:
            out.append(("zero-is-error", ref.replace("if seconds < 0:", "if seconds <= 0:")))
        return out

    def inputs(self, rng, p, n):
        out = [
            [v]
            for v in (
                0,
                1,
                5,
                59,
                60,
                61,
                65,
                119,
                120,
                3599,
                3600,
                3601,
                3605,
                3660,
                3665,
                7200,
                36000,
                86399,
                86400,
                86401,
                86460,
                90000,
                90061,
                93784,
                172800,
                360000,
                450000,
                -1,
                -60,
                -3600,
            )
        ]
        while len(out) < n:
            if rng.random() < 0.08:
                out.append([-rng.randint(1, 100)])
                continue
            d = rng.choice([0, 0, 0, 1, 2, 5])
            h = rng.choice([0, 0, 1, 2, 23, rng.randint(0, 23)])
            m = rng.choice([0, 0, 1, 59, rng.randint(0, 59)])
            s = rng.choice([0, 0, 1, 59, rng.randint(0, 59)])
            out.append([d * 86400 + h * 3600 + m * 60 + s])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_int(args[0])


WEEKENDS = {
    "sat_sun": ("Saturday or Sunday", (5, 6), (6, 7)),
    "fri_sat": ("Friday or Saturday", (4, 5), (5, 6)),
    "sun": ("Sunday", (6,), (7,)),
}


class AddBusinessDays(Family):
    name = "add_business_days"
    entry = "add_business_days"
    aliases = {
        "add_business_days": ["shift_workdays", "business_day_offset", "add_workdays", "workday_shift"],
        "holidays": ["closed_days", "days_off", "non_working_days"],
    }

    def sample_params(self, rng):
        return {
            "weekend": rng.choice(["sat_sun", "sat_sun", "fri_sat", "sun"]),
            "start_rule": rng.choice(["step", "next", "previous"]),
        }

    def signature(self, p):
        return "def add_business_days(start: str, n: int, holidays: list[str]) -> str"

    def doc(self, p):
        rule = {
            "step": (
                "`start` itself is never counted, even if it is a business day, and it need not be one: with "
                "`n` = 0 the result is `start` unchanged."
            ),
            "next": (
                "If `start` is not a business day, it is first moved forward to the first business day after "
                "it, and the stepping starts from there (that day is not counted, so with `n` = 0 it is the "
                "result). A `start` that is a business day is not moved and is not counted."
            ),
            "previous": (
                "If `start` is not a business day, it is first moved back to the last business day before "
                "it, and the stepping starts from there (that day is not counted, so with `n` = 0 it is the "
                "result). A `start` that is a business day is not moved and is not counted."
            ),
        }[p["start_rule"]]
        return (
            "Dates are strings written exactly as YYYY-MM-DD (four, two and two ASCII digits, such as "
            "'2024-03-05'). Raise ValueError if `start` or any entry of `holidays` is not of that form, is not a "
            "real day of the Gregorian calendar, or has a year before 1900 or after 2199. A business day is a day "
            f"that is not a {WEEKENDS[p['weekend']][0]} and is not in `holidays`. Return, as YYYY-MM-DD, the day "
            "reached by moving `n` business days from `start` (its year may be outside 1900 to 2199): for `n` > "
            "0, step forward one calendar day at a time, counting each business day stepped onto, and stop on the "
            f"`n`-th; for `n` < 0, step backward the same way and stop on the (-`n`)-th; for `n` = 0, do not "
            f"step. {rule} `holidays` may repeat a day or list days that are not business days anyway. `n` is "
            "from -100 to 100 and `holidays` has at most 20 entries. (2024-03-01 was a Friday.)"
        )

    def _roll(self, p):
        if p["start_rule"] == "step":
            return "pass"
        delta = "1" if p["start_rule"] == "next" else "-1"
        return src(
            """
            for _ in range(100):
                if business(day):
                    break
                day += datetime.timedelta(days=@D@)
            """,
            D=delta,
        )

    TEMPLATE = """
        import datetime
        import re

        def add_business_days(start, n, holidays):
            def parse(text):
                @PARSE@

            day = parse(start)
            @CLOSED@

            def business(d):
                return d.weekday() not in @WEEKEND@ and d not in closed

            @ROLL@
            step = 1 if n > 0 else -1
            @LEFT@
            for _ in range(1000):
                if left == 0:
                    break
                day += datetime.timedelta(days=step)
                if business(day):
                    left -= 1
            return day.isoformat()
        """
    PARSE = """
        if not re.fullmatch(@RE@, text):
            raise ValueError("not YYYY-MM-DD: " + text)
        day = datetime.date(int(text[:4]), int(text[5:7]), int(text[8:]))
        if not 1900 <= day.year <= 2199:
            raise ValueError("year out of range: " + text)
        return day
        """

    def _render(
        self, p, parse=None, closed="closed = {parse(text) for text in holidays}", weekend=None, left="left = abs(n)"
    ):
        return src(
            self.TEMPLATE,
            PARSE=parse or src(self.PARSE, RE=DATE_RE),
            CLOSED=closed,
            WEEKEND=repr(weekend or WEEKENDS[p["weekend"]][1]),
            ROLL=self._roll(p),
            LEFT=left,
        )

    def reference(self, p):
        return self._render(p)

    def variants(self, p):
        find = {
            "step": (
                "if n > 0:\n    result = days[bisect.bisect_right(days, origin) + n - 1]\n"
                "elif n < 0:\n    result = days[bisect.bisect_left(days, origin) + n]\n"
                "else:\n    result = origin"
            ),
            "next": "result = days[bisect.bisect_left(days, origin) + n]",
            "previous": "result = days[bisect.bisect_right(days, origin) - 1 + n]",
        }[p["start_rule"]]
        return [
            src(
                """
            import bisect
            import datetime

            def add_business_days(start, n, holidays):
                def read(text):
                    if len(text) != 10 or text[4] != "-" or text[7] != "-":
                        raise ValueError(text)
                    if not all(c in "0123456789" for c in text[:4] + text[5:7] + text[8:]):
                        raise ValueError(text)
                    value = datetime.date(int(text[:4]), int(text[5:7]), int(text[8:]))
                    if value.year < 1900 or value.year > 2199:
                        raise ValueError(text)
                    return value

                origin = read(start)
                off = set(map(read, holidays))
                first = origin - datetime.timedelta(days=400)
                days = []
                for k in range(801):
                    d = first + datetime.timedelta(days=k)
                    if d.isoweekday() not in @ISO@ and d not in off:
                        days.append(d)
                @FIND@
                return result.isoformat()
            """,
                ISO=repr(WEEKENDS[p["weekend"]][2]),
                FIND=find,
            )
        ]

    def misreadings(self, p):
        others = [r for r in ("step", "next", "previous") if r != p["start_rule"]]
        out = [
            ("start-rule", self._render(dict(p, start_rule=others[0]))),
            ("weekday-numbering", self._render(p, weekend=WEEKENDS[p["weekend"]][2])),
            ("ignores-holidays", self._render(p).replace(" and d not in closed", "")),
            ("counts-start", self._render(p, left="left = abs(n) - (1 if n != 0 and business(day) else 0)")),
            (
                "skips-bad-holidays",
                self._render(
                    p,
                    closed=(
                        "closed = set()\nfor text in holidays:\n    try:\n        closed.add(parse(text))\n"
                        "    except ValueError:\n        pass"
                    ),
                ),
            ),
        ]
        if p["weekend"] == "sun":
            out.append(("usual-weekend", self._render(dict(p, weekend="sat_sun"))))
        else:
            out.append(
                (
                    "lenient-dates",
                    self._render(
                        p,
                        parse=(
                            'day = datetime.datetime.strptime(text, "%Y-%m-%d").date()\n'
                            'if not 1900 <= day.year <= 2199:\n    raise ValueError("year out of range")\nreturn day'
                        ),
                    ),
                )
            )
        return out

    def inputs(self, rng, p, n):
        out = [
            ["2024-03-01", 1, []],
            ["2024-03-01", 0, []],
            ["2024-03-02", 0, []],
            ["2024-03-02", 1, []],
            ["2024-03-02", -1, []],
            ["2024-03-03", 0, []],
            ["2024-03-03", 1, []],
            ["2024-03-03", -1, []],
            ["2024-03-04", -1, []],
            ["2024-03-04", 0, []],
            ["2024-03-04", 5, []],
            ["2024-03-08", -5, []],
            ["2024-03-04", 1, ["2024-03-05"]],
            ["2024-03-01", 1, ["2024-03-04"]],
            ["2024-03-01", 2, ["2024-03-02", "2024-03-02"]],
            ["2024-03-04", 0, ["2024-03-04"]],
            ["2024-03-04", 1, ["2024-03-04"]],
            ["2024-03-04", -1, ["2024-03-04"]],
            ["2024-02-28", 2, []],
            ["2023-12-29", 1, ["2024-01-01"]],
            ["2024-01-02", -1, ["2024-01-01"]],
            ["2024-03-07", 1, []],
            ["2024-03-07", 2, []],
            ["2024-03-09", -2, []],
            ["2024-03-05", 10, []],
            ["2024-03-05", -10, []],
            ["2024-3-4", 1, []],
            ["2024-02-30", 1, []],
            ["2023-02-29", 0, []],
            ["2024-03-04", 1, ["2024-13-01"]],
            ["2024-03-04", 1, ["x"]],
            ["2024-03-04", 1, ["2024-3-5"]],
            ["1899-12-31", 1, []],
            ["1900-01-01", 1, []],
            ["2199-12-31", 3, []],
            ["2200-01-01", 1, []],
            ["2024/03/04", 1, []],
            ["", 0, []],
            ["2024-03-04 ", 1, []],
        ]
        base = datetime.date(2024, 1, 1)
        while len(out) < n:
            start = _random_date(rng, base, 400)
            k = rng.choice([0, 0, 1, 1, 2, 3, 5, -1, -1, -2, -3, -5, rng.randint(-30, 30)])
            d0 = datetime.date.fromisoformat(start)
            hol = [(d0 + datetime.timedelta(days=rng.randint(-6, 8))).isoformat() for _ in range(rng.randint(0, 3))]
            if rng.random() < 0.04:
                hol.append(rng.choice(["2024-02-30", "2024-1-05", "bad"]))
            out.append([start, k, hol])
        return out

    def valid(self, p, args):
        return (
            arity(args, 3)
            and is_str(args[0])
            and is_int(args[1], -100, 100)
            and isinstance(args[2], list)
            and len(args[2]) <= 20
            and all(is_str(h) for h in args[2])
        )


STARTS = {
    "monday": ("Monday", "Sunday", 0, 1),
    "sunday": ("Sunday", "Saturday", 6, 7),
    "saturday": ("Saturday", "Friday", 5, 6),
}


class WeekNumber(Family):
    name = "week_number"
    entry = "week_number"
    aliases = {"week_number": ["week_of_year", "year_week", "calendar_week", "week_index"]}

    def sample_params(self, rng):
        first = rng.choice(["jan1", "full", "four"])
        return {
            "start": rng.choice(["monday", "monday", "sunday", "saturday"]),
            "first": first,
            "before": rng.choice(["zero", "previous"]) if first != "jan1" else "zero",
        }

    def signature(self, p):
        return "def week_number(date: str) -> int"

    def doc(self, p):
        day, last = STARTS[p["start"]][:2]
        first = {
            "jan1": "the week that contains January 1 (it may begin in December of the year before)",
            "full": f"the first week whose seven days are all in the year, that is, the week that begins on the "
            f"year's first {day}",
            "four": "the first week that has at least four of its seven days in the year: the week containing "
            "January 1 if at least four of its days are in January, otherwise the week after it",
        }[p["first"]]
        before = {
            ("jan1", "zero"): "",
            ("full", "zero"): " Days of January before week 1 are in week 0.",
            ("four", "zero"): " Days of January before week 1 are in week 0.",
            ("full", "previous"): " Days of January before week 1 get the number that their week (the one holding "
            "December 31 of the year before) has in the year before, counted by these same "
            "rules, such as 52 or 53.",
            ("four", "previous"): " Days of January before week 1 get the number that their week (the one holding "
            "December 31 of the year before) has in the year before, counted by these same "
            "rules, such as 52 or 53.",
        }[(p["first"], p["before"])]
        return (
            "`date` is a string written exactly as YYYY-MM-DD (four, two and two ASCII digits) that names a "
            "real day of the Gregorian calendar with a year from 1900 to 2199; raise ValueError for anything "
            f"else. Weeks run from {day} to {last}. Week 1 of a year is {first}. The weeks after it are numbered "
            "2, 3 and so on through December 31: a day in late December is never put in week 1 of the next "
            f"year.{before} Return the week number of `date` as an int. (2024-01-01 was a Monday.)"
        )

    def _first(self, p, first=None, back_cut="3", full_mod=True):
        rule = first or p["first"]
        if rule == "jan1":
            return "return jan1 - datetime.timedelta(days=back)"
        if rule == "full":
            shift = "(7 - back) % 7" if full_mod else "7 - back"
            return f"return jan1 + datetime.timedelta(days={shift})"
        return (
            f"if back <= {back_cut}:\n    return jan1 - datetime.timedelta(days=back)\n"
            "return jan1 + datetime.timedelta(days=7 - back)"
        )

    def _before(self, p, before=None):
        return "first = week_one(day.year - 1)" if (before or p["before"]) == "previous" else "return 0"

    TEMPLATE = """
        import datetime
        import re

        def week_number(date):
            if not re.fullmatch(@RE@, date):
                raise ValueError("not YYYY-MM-DD: " + date)
            day = datetime.date(int(date[:4]), int(date[5:7]), int(date[8:]))
            if not 1900 <= day.year <= 2199:
                raise ValueError("year out of range: " + date)

            def week_one(year):
                jan1 = datetime.date(year, 1, 1)
                back = (jan1.weekday() - @START@) % 7
                @FIRST@

            first = week_one(day.year)
            if day < first:
                @BEFORE@
            return @RESULT@
        """

    def _render(self, p, first=None, before=None, result="(day - first).days // 7 + 1", start=None):
        return src(
            self.TEMPLATE,
            RE=DATE_RE,
            START=str(STARTS[start or p["start"]][2]),
            FIRST=first or self._first(p),
            BEFORE=before or self._before(p),
            RESULT=result,
        )

    def reference(self, p):
        return self._render(p)

    def variants(self, p):
        init = {"jan1": "1", "full": "1 if pos == 0 else 0", "four": "1 if pos <= 3 else 0"}[p["first"]]
        prev = (
            "if week == 0:\n    week = count(datetime.date(target.year - 1, 12, 31))"
            if p["before"] == "previous"
            else "pass"
        )
        return [
            src(
                """
            import datetime

            def week_number(date):
                ok = len(date) == 10 and date[4] == "-" and date[7] == "-"
                if not ok or not all(c in "0123456789" for k, c in enumerate(date) if k not in (4, 7)):
                    raise ValueError(date)
                target = datetime.date(int(date[:4]), int(date[5:7]), int(date[8:]))
                if target.year < 1900 or target.year > 2199:
                    raise ValueError(date)

                def count(t):
                    cur = datetime.date(t.year, 1, 1)
                    pos = (cur.isoweekday() - @ISO@) % 7
                    week = @INIT@
                    while cur < t:
                        cur += datetime.timedelta(days=1)
                        if cur.isoweekday() == @ISO@:
                            week += 1
                    return week

                week = count(target)
                @PREV@
                return week
            """,
                ISO=str(STARTS[p["start"]][3]),
                INIT=init,
                PREV=prev,
            )
        ]

    def misreadings(self, p):
        other_start = {"monday": "sunday", "sunday": "monday", "saturday": "sunday"}[p["start"]]
        rules = [r for r in ("jan1", "full", "four") if r != p["first"]]
        out = [
            ("week-start", self._render(p, start=other_start)),
            ("first-week-" + rules[0], self._render(p, first=self._first(p, rules[0]))),
            ("zero-based", self._render(p, result="(day - first).days // 7")),
        ]
        if p["first"] == "jan1":
            out += [
                ("first-week-" + rules[1], self._render(p, first=self._first(p, rules[1]))),
                ("weeks-from-jan1", self._render(p, result="(day - datetime.date(day.year, 1, 1)).days // 7 + 1")),
            ]
        else:
            out.append(
                (
                    "before-week-1",
                    self._render(p, before=self._before(p, "zero" if p["before"] == "previous" else "previous")),
                )
            )
            if p["first"] == "full":
                out.append(("full-week-after-jan1", self._render(p, first=self._first(p, full_mod=False))))
            else:
                out.append(("more-than-four-days", self._render(p, first=self._first(p, back_cut="2"))))
                if p["start"] == "monday" and p["before"] == "previous":
                    out.append(("iso-calendar", self._render(p, result="day.isocalendar()[1]")))
        return out[:6]

    def inputs(self, rng, p, n):
        out = []
        for y in (2021, 2023, 2024, 2025, 2026, 2027):
            for md in ("01-01", "01-02", "01-03", "01-04", "01-05", "01-06", "01-07", "01-08", "12-28", "12-31"):
                out.append([f"{y}-{md}"])
        out += [
            ["2024-02-29"],
            ["2023-02-29"],
            ["2024-1-05"],
            ["2024/01/05"],
            ["1899-12-31"],
            ["1900-01-01"],
            ["1900-01-07"],
            ["2199-12-31"],
            ["2200-01-01"],
            [""],
            ["2024-01-05 "],
            ["2024-13-01"],
            ["2024-06-15"],
            ["2022-01-01"],
            ["2022-01-02"],
            ["2022-01-03"],
            ["2020-12-31"],
            ["2015-12-31"],
        ]
        base = datetime.date(1995, 1, 1)
        while len(out) < n:
            if rng.random() < 0.5:
                y = rng.randint(1995, 2035)
                d = datetime.date(y, 1, 1) + datetime.timedelta(
                    days=rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, rng.randint(0, 364)])
                )
                out.append([d.isoformat()])
            else:
                out.append([_random_date(rng, base, 15000)])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0])


class MixedFraction(Family):
    name = "mixed_fraction"
    entry = "format_fraction"
    aliases = {
        "format_fraction": ["fraction_text", "render_fraction", "fraction_to_str", "show_fraction"],
        "num": ["numer", "top", "dividend"],
        "den": ["denom", "bottom", "divisor"],
    }

    def sample_params(self, rng):
        form = rng.choice(["mixed", "mixed", "improper"])
        return {
            "form": form,
            "neg": rng.choice(["trunc", "floor"]) if form == "mixed" else "",
            "unit": rng.choice(["bare", "over_one"]) if form == "improper" else "",
        }

    def signature(self, p):
        return "def format_fraction(num: int, den: int) -> str"

    def doc(self, p):
        spaces = "no spaces" if p["form"] == "improper" else "no spaces other than the one described below"
        head = (
            "Write the value of the fraction `num` / `den` as a string in lowest terms. `den` may be negative: "
            f"1 / -2 is the same value as -1 / 2. Numbers are written in decimal with no '+' and {spaces}. "
        )
        whole = "A value that is a whole number is written as just that integer: 0 is '0' and 6 / -2 is '-3'. "
        if p["form"] == "improper" and p["unit"] == "over_one":
            body = (
                "Every value, whole numbers included, is written as p/q in lowest terms with q >= 1 and the "
                "sign, if any, in front of p: 7 / 3 is '7/3', 4 / -6 is '-2/3', 4 / 2 is '2/1', 0 / 5 is '0/1' "
                "and 6 / -2 is '-3/1'."
            )
        elif p["form"] == "improper":
            body = whole + (
                "Any other value is written as p/q in lowest terms with q >= 2 and the sign, if any, in "
                "front of p: 7 / 3 is '7/3' and 4 / -6 is '-2/3'."
            )
        elif p["neg"] == "trunc":
            body = whole + (
                "Any other value is a mixed number: the whole part, one space, then the fractional part "
                "p/q in lowest terms with 0 < p < q; if the whole part is 0, it and the space are left "
                "out. A negative value is written as '-' followed by the mixed number of its absolute "
                "value. So 7 / 3 is '2 1/3', 4 / 6 is '2/3', -7 / 3 is '-2 1/3' and -1 / 3 is '-1/3'."
            )
        else:
            body = whole + (
                "Any other value is a mixed number w p/q: w is the largest integer not greater than the "
                "value, then one space, then p/q, the value minus w in lowest terms (0 < p < q); if w is "
                "0, it and the space are left out. So 7 / 3 is '2 1/3', 4 / 6 is '2/3', -7 / 3 is "
                "'-3 2/3' (meaning -3 + 2/3) and -1 / 3 is '-1 2/3'."
            )
        return head + body + " Raise ValueError if `den` is 0."

    def _body(self, p):
        if p["form"] == "improper":
            if p["unit"] == "over_one":
                return 'return str(num) + "/" + str(den)'
            return 'if den == 1:\n    return str(num)\nreturn str(num) + "/" + str(den)'
        if p["neg"] == "trunc":
            return (
                "if den == 1:\n    return str(num)\n"
                'sign = "-" if num < 0 else ""\n'
                "whole, rest = divmod(abs(num), den)\n"
                'if whole == 0:\n    return sign + str(rest) + "/" + str(den)\n'
                'return sign + str(whole) + " " + str(rest) + "/" + str(den)'
            )
        return (
            "if den == 1:\n    return str(num)\n"
            "whole, rest = divmod(num, den)\n"
            'if whole == 0:\n    return str(rest) + "/" + str(den)\n'
            'return str(whole) + " " + str(rest) + "/" + str(den)'
        )

    TEMPLATE = """
        import math

        def format_fraction(num, den):
            if den == 0:
                raise ValueError("the denominator is 0")
            if den < 0:
                num, den = -num, -den
            g = math.gcd(num, den)
            num, den = num // g, den // g
            @BODY@
        """

    def reference(self, p):
        return src(self.TEMPLATE, BODY=self._body(p))

    def variants(self, p):
        if p["form"] == "improper":
            tail = (
                'return sign + str(p) + "/" + str(q)'
                if p["unit"] == "over_one"
                else 'if q == 1:\n    return sign + str(p)\nreturn sign + str(p) + "/" + str(q)'
            )
        elif p["neg"] == "trunc":
            tail = (
                "if q == 1:\n    return sign + str(p)\n"
                "w, r = p // q, p % q\n"
                'text = (str(w) + " " if w else "") + str(r) + "/" + str(q)\n'
                "return sign + text"
            )
        else:
            tail = (
                "if q == 1:\n    return sign + str(p)\n"
                "if sign:\n    w, r = -(p // q) - 1, q - p % q\n"
                "else:\n    w, r = p // q, p % q\n"
                'return (str(w) + " " if w else "") + str(r) + "/" + str(q)'
            )
        return [
            src(
                """
            def format_fraction(num, den):
                if not den:
                    raise ValueError("zero denominator")
                a, b = abs(num), abs(den)
                while b:
                    a, b = b, a % b
                p, q = abs(num) // a, abs(den) // a
                sign = "-" if num != 0 and (num < 0) != (den < 0) else ""
                @TAIL@
            """,
                TAIL=tail,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        early = ref.replace("    if den == 1:\n        return str(num)\n", "").replace(
            "    g = math.gcd(num, den)\n", "    if den == 1:\n        return str(num)\n    g = math.gcd(num, den)\n"
        )
        out = [
            ("not-reduced", ref.replace("g = math.gcd(num, den)", "g = 1")),
            ("negative-denominator-kept", ref.replace("    if den < 0:\n        num, den = -num, -den\n", "")),
            ("no-zero-check", ref.replace('    if den == 0:\n        raise ValueError("the denominator is 0")\n', "")),
        ]
        if p["form"] == "improper":
            out.append(
                ("whole-number-rule", self.reference(dict(p, unit="bare" if p["unit"] == "over_one" else "over_one")))
            )
            if p["unit"] == "bare":
                out.append(("whole-check-before-reducing", early))
        else:
            out.append(("negative-rule", self.reference(dict(p, neg="floor" if p["neg"] == "trunc" else "trunc"))))
            out.append(("whole-check-before-reducing", early))
            out.append(("keeps-zero-whole", ref.replace("if whole == 0:", "if False:")))
        return out

    def inputs(self, rng, p, n):
        out = [
            [0, 5],
            [0, -5],
            [5, 0],
            [0, 0],
            [-3, 0],
            [1, 2],
            [2, 4],
            [4, 2],
            [6, -3],
            [-6, 3],
            [6, -2],
            [7, 3],
            [-7, 3],
            [7, -3],
            [-7, -3],
            [1, -2],
            [-1, 3],
            [1, 3],
            [-1, -3],
            [3, 1],
            [10, 4],
            [-10, 4],
            [9, 6],
            [-9, 6],
            [4, 6],
            [4, -6],
            [1, 1],
            [-1, 1],
            [12, 8],
            [-12, 8],
            [100, 7],
            [-100, 7],
            [5, 5],
            [3, 9],
            [-3, 9],
            [14, 4],
            [-14, -4],
            [11, -4],
        ]
        while len(out) < n:
            num = rng.randint(-30, 30)
            den = rng.choice([rng.randint(-12, 12), rng.randint(1, 9), 2, 3, 4, -4])
            out.append([num, den])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_int(args[0]) and is_int(args[1])


class RoundToIncrement(Family):
    name = "round_to_increment"
    entry = "round_to_increment"
    aliases = {
        "round_to_increment": ["round_to_step", "snap_to_multiple", "quantize_cents", "round_multiple"],
        "step": ["increment", "quantum", "unit_size"],
    }

    def sample_params(self, rng):
        mode = rng.choice(["nearest", "nearest", "up", "down"])
        return {
            "mode": mode,
            "ties": rng.choice(["up", "down", "even"]) if mode == "nearest" else "",
            "sides": rng.choice(["line", "magnitude"]),
        }

    def signature(self, p):
        return "def round_to_increment(cents: int, step: int) -> int"

    def _plain(self, p):
        if p["mode"] == "up":
            return "the smallest multiple of `step` that is >= `cents` (with `step` 10, 21 gives 30)"
        if p["mode"] == "down":
            return "the largest multiple of `step` that is <= `cents` (with `step` 10, 29 gives 20)"
        tie = {
            "up": "the larger one",
            "down": "the smaller one",
            "even": "the one that is an even multiple of `step` (k times `step` with k even)",
        }[p["ties"]]
        ex = {
            "up": "25 gives 30 and 35 gives 40",
            "down": "25 gives 20 and 35 gives 30",
            "even": "25 gives 20 and 35 gives 40",
        }[p["ties"]]
        return (
            f"the multiple of `step` nearest to `cents`; when `cents` is exactly halfway between two multiples, "
            f"it is {tie} (with `step` 10, 24 gives 20, 26 gives 30, {ex})"
        )

    def _negative(self, p):
        if p["mode"] == "nearest" and p["ties"] == "even":
            return "Negative `cents` follow the same rule, so with `step` 10, -25 gives -20 and -35 gives -40."
        key = (p["mode"], p["ties"], p["sides"])
        ex = {
            ("up", "", "line"): "-21 gives -20",
            ("down", "", "line"): "-21 gives -30",
            ("nearest", "up", "line"): "-25 gives -20",
            ("nearest", "down", "line"): "-25 gives -30",
            ("up", "", "magnitude"): "-21 gives -30",
            ("down", "", "magnitude"): "-29 gives -20",
            ("nearest", "up", "magnitude"): "-25 gives -30",
            ("nearest", "down", "magnitude"): "-25 gives -20",
        }[key]
        if p["sides"] == "line":
            return (
                "For negative `cents` the same rule holds on the number line, where larger means closer to "
                f"positive infinity, so with `step` 10, {ex}."
            )
        return (
            "A negative `cents` is rounded by its size: round its absolute value by the rule above and make the "
            f"result negative, so with `step` 10, {ex}."
        )

    def doc(self, p):
        return (
            f"Round the integer `cents` to a multiple of `step` and return it. For `cents` >= 0 the result is "
            f"{self._plain(p)}. {self._negative(p)} A multiple of `step` is returned unchanged. Raise ValueError "
            "if `step` < 1."
        )

    def _rule(self, p, mode=None, ties=None):
        mode = mode or p["mode"]
        ties = ties or p["ties"]
        if mode == "up":
            return "result = low if r == 0 else low + step"
        if mode == "down":
            return "result = low"
        return {
            "up": "result = low + step if 2 * r >= step else low",
            "down": "result = low + step if 2 * r > step else low",
            "even": "result = low + step if 2 * r > step or (2 * r == step and low // step % 2 == 1) else low",
        }[ties]

    TEMPLATE = """
        def round_to_increment(cents, step):
            if step < 1:
                raise ValueError("step must be at least 1")
            @PRE@
            low = x // step * step
            r = x - low
            @RULE@
            return @RET@
        """

    def _render(self, p, rule=None, sides=None, low=None):
        mag = (sides or p["sides"]) == "magnitude"
        out = src(
            self.TEMPLATE,
            PRE="x = abs(cents)" if mag else "x = cents",
            RULE=rule or self._rule(p),
            RET="-result if cents < 0 else result" if mag else "result",
        )
        if low:
            out = out.replace("low = x // step * step", low)
        return out

    def reference(self, p):
        return self._render(p)

    def variants(self, p):
        if p["mode"] == "up":
            pick = "return above"
        elif p["mode"] == "down":
            pick = "return below"
        else:
            tie = {
                "up": "return above",
                "down": "return below",
                "even": "return below if (below // step) % 2 == 0 else above",
            }[p["ties"]]
            pick = "if v - below < above - v:\n    return below\nif above - v < v - below:\n    return above\n" + tie
        call = (
            "return -pick(-cents) if cents < 0 else pick(cents)" if p["sides"] == "magnitude" else "return pick(cents)"
        )
        return [
            src(
                """
            def round_to_increment(cents, step):
                if not step >= 1:
                    raise ValueError("bad step")

                def pick(v):
                    below = v - v % step
                    above = below if below == v else below + step
                    @PICK@

                @CALL@
            """,
                PICK=pick,
                CALL=call,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        out = []
        symmetric = p["mode"] == "nearest" and p["ties"] == "even"
        if not symmetric:
            out.append(("negative-rule", self._render(p, sides="line" if p["sides"] == "magnitude" else "magnitude")))
        if p["mode"] == "nearest":
            for t in [t for t in ("up", "down", "even") if t != p["ties"]]:
                out.append((f"ties-{t}", self._render(p, rule=self._rule(p, ties=t))))
            if p["ties"] != "down":
                out.append(
                    (
                        "half-is-floor-of-step",
                        ref.replace("2 * r >= step", "r >= step // 2")
                        .replace("2 * r > step", "r > step // 2")
                        .replace("2 * r == step", "r == step // 2"),
                    )
                )
        else:
            out.append(
                ("directed-read-as-nearest", self._render(p, rule=self._rule(p, mode="nearest", ties=p["mode"])))
            )
            if p["mode"] == "up":
                out.append(("exact-multiple-moves", self._render(p, rule="result = low + step")))
            else:
                out.append(("strictly-below", self._render(p, rule="result = low - step if r == 0 else low")))
        out.append(
            (
                "no-step-check",
                ref.replace('    if step < 1:\n        raise ValueError("step must be at least 1")\n', ""),
            )
        )
        if p["sides"] == "line" and p["mode"] != "down":
            out.append(
                ("truncating-division", self._render(p, low="low = abs(x) // step * step * (1 if x >= 0 else -1)"))
            )
        return out[:6]

    def inputs(self, rng, p, n):
        out = [
            [25, 10],
            [-25, 10],
            [24, 10],
            [26, 10],
            [-24, 10],
            [-26, 10],
            [35, 10],
            [-35, 10],
            [15, 10],
            [-15, 10],
            [0, 10],
            [20, 10],
            [-20, 10],
            [21, 10],
            [-21, 10],
            [29, 10],
            [-29, 10],
            [7, 5],
            [-7, 5],
            [2, 5],
            [-2, 5],
            [3, 5],
            [-3, 5],
            [5, 1],
            [-5, 1],
            [7, 0],
            [7, -5],
            [0, 0],
            [12, 4],
            [-6, 4],
            [-2, 4],
            [2, 4],
            [6, 4],
            [250, 100],
            [-150, 100],
            [1234, 25],
            [-1234, 25],
            [1250, 500],
            [-1250, 500],
            [1, 3],
            [-1, 3],
            [4, 3],
            [-4, 3],
            [5, 2],
            [-5, 2],
            [1, 2],
            [-1, 2],
        ]
        while len(out) < n:
            step = rng.choice([1, 2, 3, 4, 5, 5, 10, 10, 25, 50, 100, rng.randint(-2, 12)])
            k = rng.randint(-20, 20)
            half = step // 2 if step > 0 else 0
            off = rng.choice([0, half, half, -half, half + 1, half - 1, rng.randint(-abs(step), abs(step))])
            out.append([k * max(step, 1) + off, step])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_int(args[0]) and is_int(args[1])


ONES = [
    "",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


class NumberToWords(Family):
    name = "number_to_words"
    entry = "number_to_words"
    aliases = {"number_to_words": ["spell_number", "int_to_words", "say_number", "number_in_words"]}

    def sample_params(self, rng):
        return {
            "hyphen": rng.random() < 0.5,
            "and_rule": rng.choice(["none", "hundred", "last"]),
            "neg": rng.choice(["minus", "negative", "raise"]),
        }

    def signature(self, p):
        return "def number_to_words(n: int) -> str"

    def doc(self, p):
        join = "a hyphen, so 42 is 'forty-two'" if p["hyphen"] else "a space, so 42 is 'forty two'"
        and_rule = {
            "none": "The word 'and' is never used: 105 is 'one hundred five'.",
            "hundred": (
                "When the hundreds digit is not 0 and the last two digits are not 00, the word 'and' goes "
                "right after 'hundred': 105 is 'one hundred and five', but 1005 is 'one thousand five'."
            ),
            "last": (
                "When the absolute value is 100 or more and its last two digits are not 00, the word 'and' goes "
                "just before the words for the last two digits: 105 is 'one hundred and five', 1005 is 'one "
                "thousand and five' and 2340 is 'two thousand three hundred and forty'."
            ),
        }[p["and_rule"]]
        if p["neg"] == "raise":
            neg = "Raise ValueError if `n` < 0 or `n` > 9999."
        else:
            neg = (
                f"A negative `n` is the word '{'minus' if p['neg'] == 'minus' else 'negative'}' followed by the "
                "words for its absolute value. Raise ValueError if `n` < -9999 or `n` > 9999."
            )
        return (
            "Spell the integer `n` in lowercase English words separated by single spaces. The words for 1 to 19 "
            "are one, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen, fourteen, "
            "fifteen, sixteen, seventeen, eighteen, nineteen, and the tens are twenty, thirty, forty, fifty, "
            "sixty, seventy, eighty, ninety. 0 is 'zero'. Otherwise write, in order: the thousands digit's word "
            "and 'thousand' if that digit is not 0; the hundreds digit's word and 'hundred' if that digit is not "
            "0; then, if the last two digits are not 00, their value: 1 to 19 as one word, a multiple of ten as "
            f"its tens word, and any other value as the tens word and the units word joined by {join}. Nothing "
            "else is added, so 1000 is 'one thousand' and 1100 is 'one thousand one hundred'. "
            f"{and_rule} {neg}"
        )

    def _and(self, p, rule=None):
        return {
            "none": "pass",
            "hundred": 'if n // 100 % 10:\n    words.append("and")',
            "last": 'if n >= 100:\n    words.append("and")',
        }[rule or p["and_rule"]]

    def _neg(self, p, neg=None):
        neg = neg or p["neg"]
        if neg == "raise":
            return "pass"
        return f'if n < 0:\n    words.append("{neg}")\n    n = -n'

    TEMPLATE = """
        def number_to_words(n):
            if n > 9999 or n < @LOW@:
                raise ValueError("n is out of range")
            if n == 0:
                return "zero"
            ones = @ONES@
            tens = @TENS@
            words = []
            @NEG@
            if n >= 1000:
                words += [ones[n // 1000], "thousand"]
            if n // 100 % 10:
                words += [ones[n // 100 % 10], "hundred"]
            rest = n % 100
            @AND_OUT@
            if rest:
                @AND@
                if rest < 20:
                    words.append(ones[rest])
                elif rest % 10 == 0:
                    words.append(tens[rest // 10])
                else:
                    words.append(tens[rest // 10] + @JOIN@ + ones[rest % 10])
            return " ".join(words)
        """

    def _render(self, p, hyphen=None, and_rule=None, neg=None, and_out=False):
        hyphen = p["hyphen"] if hyphen is None else hyphen
        neg = neg or p["neg"]
        and_code = self._and(p, and_rule)
        return src(
            self.TEMPLATE,
            LOW="0" if neg == "raise" else "-9999",
            ONES=repr(ONES),
            TENS=repr(TENS),
            NEG=self._neg(p, neg),
            AND_OUT=and_code if and_out else "pass",
            AND="pass" if and_out else and_code,
            JOIN=repr("-" if hyphen else " "),
        )

    def reference(self, p):
        return self._render(p)

    def variants(self, p):
        cond = {"none": "False", "hundred": "hu != 0", "last": "th != 0 or hu != 0"}[p["and_rule"]]
        low = "0" if p["neg"] == "raise" else "-9999"
        prefix = "" if p["neg"] == "raise" else p["neg"] + " "
        return [
            src(
                """
            def number_to_words(n):
                if not @LOW@ <= n <= 9999:
                    raise ValueError("out of range")
                small = "zero one two three four five six seven eight nine ten eleven twelve thirteen".split()
                small += "fourteen fifteen sixteen seventeen eighteen nineteen".split()
                decades = dict(zip(range(2, 10), "twenty thirty forty fifty sixty seventy eighty ninety".split()))
                if n == 0:
                    return "zero"
                th, hu, te, un = (int(c) for c in str(abs(n)).rjust(4, "0"))
                parts = []
                if th:
                    parts.append(small[th] + " thousand")
                if hu:
                    parts.append(small[hu] + " hundred")
                last = 10 * te + un
                if last:
                    if te < 2:
                        word = small[last]
                    elif un == 0:
                        word = decades[te]
                    else:
                        word = decades[te] + @JOIN@ + small[un]
                    parts.append("and " + word if @COND@ else word)
                text = " ".join(parts)
                return @PREFIX@ + text if n < 0 else text
            """,
                LOW=low,
                JOIN=repr("-" if p["hyphen"] else " "),
                COND=cond,
                PREFIX=repr(prefix),
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        others = [r for r in ("none", "hundred", "last") if r != p["and_rule"]]
        out = [
            ("hyphen-rule", self._render(p, hyphen=not p["hyphen"])),
            ("and-rule-" + others[0], self._render(p, and_rule=others[0])),
            ("and-rule-" + others[1], self._render(p, and_rule=others[1])),
            ("accepts-10000", ref.replace("if n > 9999", "if n > 10000")),
        ]
        if p["and_rule"] != "none":
            out.append(("and-before-nothing", self._render(p, and_out=True)))
        other_neg = {"minus": "negative", "negative": "minus", "raise": "minus"}[p["neg"]]
        out.append(("negative-rule", self._render(p, neg=other_neg)))
        return out[:6]

    def inputs(self, rng, p, n):
        out = [
            [v]
            for v in (
                0,
                1,
                9,
                10,
                11,
                12,
                13,
                15,
                19,
                20,
                21,
                30,
                40,
                42,
                99,
                100,
                101,
                105,
                110,
                115,
                120,
                121,
                200,
                999,
                1000,
                1001,
                1005,
                1010,
                1015,
                1020,
                1100,
                1105,
                1250,
                2000,
                2020,
                2340,
                9999,
                10000,
                -1,
                -42,
                -105,
                -1005,
                -9999,
                -10000,
                12345,
                -12345,
            )
        ]
        while len(out) < n:
            digits = [rng.choice([0, 0, 1, rng.randint(0, 9)]) for _ in range(4)]
            if rng.random() < 0.3:
                digits[2] = rng.choice([1, 2, 4])
            value = int("".join(map(str, digits)))
            if rng.random() < 0.15:
                value = -value
            if rng.random() < 0.03:
                value = rng.choice([10000, 10001, -10000, 99999])
            out.append([value])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_int(args[0])


class SplitAmount(Family):
    name = "split_amount"
    entry = "split_amount"
    aliases = {
        "split_amount": ["allocate_cents", "divide_amount", "prorate_amount", "share_out"],
        "weights": ["ratios", "proportions", "parts_weights"],
    }

    def sample_params(self, rng):
        return {
            "rule": rng.choice(["first", "last", "largest_low", "largest_high"]),
            "zeros": rng.choice(["allowed", "error"]),
        }

    def signature(self, p):
        return "def split_amount(cents: int, weights: list[int]) -> list[int]"

    def doc(self, p):
        rule = {
            "first": "the first L parts that have a nonzero weight, in list order, get one each",
            "last": "the last L parts that have a nonzero weight get one each",
            "largest_low": (
                "the L parts with the largest remainders `cents` * w mod total get one each; between "
                "equal remainders, the part earlier in the list is chosen first"
            ),
            "largest_high": (
                "the L parts with the largest remainders `cents` * w mod total get one each; between "
                "equal remainders, the part later in the list is chosen first"
            ),
        }[p["rule"]]
        ex = {"first": "[2, 2, 1]", "last": "[1, 2, 2]", "largest_low": "[1, 3, 1]", "largest_high": "[1, 3, 1]"}[
            p["rule"]
        ]
        ex3 = {
            "first": "[1, 1, 1, 0]",
            "last": "[0, 1, 1, 1]",
            "largest_low": "[1, 1, 1, 0]",
            "largest_high": "[0, 1, 1, 1]",
        }[p["rule"]]
        zeros = (
            "A weight may be 0: its part is 0 and it never gets an extra cent. Raise ValueError if every weight is 0."
            if p["zeros"] == "allowed"
            else "Raise ValueError if any weight is 0."
        )
        return (
            "Split `cents` into whole-cent parts in proportion to `weights`, one part per weight, and return "
            "the parts as a list in the order of `weights`; the parts add up to `cents`. Let total be the sum of "
            "`weights`. Each part first gets the floor of `cents` * w / total, where w is its weight. The L cents "
            f"still left over (fewer than the number of parts) are then given out one cent each: {rule}. So 5 "
            f"split by [1, 2, 1] gives {ex} and 3 split by [1, 1, 1, 1] gives {ex3}. {zeros} Raise ValueError if "
            "`cents` < 0, if `weights` is empty, or if any weight is negative."
        )

    def _order(self, p, rule=None, skip_zero=True):
        rule = rule or p["rule"]
        keep = " if w > 0" if skip_zero else ""
        if rule == "first":
            return f"order = [i for i, w in enumerate(weights){keep}]"
        if rule == "last":
            return f"order = [i for i, w in enumerate(weights){keep}][::-1]"
        tie = "i" if rule == "largest_low" else "-i"
        return f"order = sorted(range(len(weights)), key=lambda i: (-(cents * weights[i] % total), {tie}))"

    def _zero(self, p, zeros=None):
        if (zeros or p["zeros"]) == "error":
            return 'if 0 in weights:\n    raise ValueError("a weight is 0")'
        return 'if sum(weights) == 0:\n    raise ValueError("every weight is 0")'

    TEMPLATE = """
        def split_amount(cents, weights):
            if cents < 0 or not weights or any(w < 0 for w in weights):
                raise ValueError("bad cents or weights")
            @ZERO@
            total = sum(weights)
            parts = [cents * w // total for w in weights]
            left = cents - sum(parts)
            @ORDER@
            @GIVE@
            return parts
        """
    GIVE = "for i in order[:left]:\n    parts[i] += 1"

    def _render(self, p, order=None, zero=None, give=None):
        return src(self.TEMPLATE, ZERO=zero or self._zero(p), ORDER=order or self._order(p), GIVE=give or self.GIVE)

    def reference(self, p):
        return self._render(p)

    def variants(self, p):
        beats = {
            "first": "j < i",
            "last": "j > i",
            "largest_low": "rems[j] > rems[i] or (rems[j] == rems[i] and j < i)",
            "largest_high": "rems[j] > rems[i] or (rems[j] == rems[i] and j > i)",
        }[p["rule"]]
        bad = "w <= 0" if p["zeros"] == "error" else "w < 0"
        return [
            src(
                """
            def split_amount(cents, weights):
                if cents < 0:
                    raise ValueError("negative amount")
                if len(weights) == 0:
                    raise ValueError("no weights")
                total = 0
                for w in weights:
                    if @BAD@:
                        raise ValueError("bad weight")
                    total += w
                if total == 0:
                    raise ValueError("weights sum to 0")
                shares, rems = [], []
                for w in weights:
                    q, r = divmod(cents * w, total)
                    shares.append(q)
                    rems.append(r)
                extra = sum(rems) // total
                result = []
                for i in range(len(weights)):
                    ahead = 0
                    for j in range(len(weights)):
                        if j != i and weights[j] > 0 and (@BEATS@):
                            ahead += 1
                    gets = weights[i] > 0 and ahead < extra
                    result.append(shares[i] + (1 if gets else 0))
                return result
            """,
                BAD=bad,
                BEATS=beats,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        rule = p["rule"]
        out = []
        if rule in ("first", "last"):
            out.append(
                ("remainder-rule", self._render(p, order=self._order(p, "last" if rule == "first" else "first")))
            )
            if p["zeros"] == "allowed":
                out.append(("extras-to-zero-weights", self._render(p, order=self._order(p, skip_zero=False))))
            target = "0" if rule == "first" else "-1"
            out.append(("one-part-takes-all", self._render(p, give=f"if left:\n    parts[{target}] += left")))
        else:
            out.append(
                ("remainder-rule", self._render(p, order=self._order(p, "first" if rule == "largest_low" else "last")))
            )
            out.append(
                (
                    "tie-rule",
                    self._render(p, order=self._order(p, "largest_high" if rule == "largest_low" else "largest_low")),
                )
            )
            tie = "i" if rule == "largest_low" else "-i"
            out.append(
                (
                    "largest-weight-first",
                    self._render(p, order=f"order = sorted(range(len(weights)), key=lambda i: (-weights[i], {tie}))"),
                )
            )
        out.append(
            ("zero-weight-rule", self._render(p, zero=self._zero(p, "allowed" if p["zeros"] == "error" else "error")))
        )
        out.append(("negative-cents-allowed", ref.replace("if cents < 0 or not weights", "if not weights")))
        out.append(
            (
                "empty-gives-empty",
                ref.replace(
                    "if cents < 0 or not weights or any(w < 0 for w in weights):",
                    "if not weights:\n        return []\n    if cents < 0 or any(w < 0 for w in weights):",
                ),
            )
        )
        return out[:6]

    def inputs(self, rng, p, n):
        out = [
            [10, [1, 1, 1]],
            [5, [1, 2, 1]],
            [3, [1, 1, 1, 1]],
            [1, [1, 1]],
            [100, [1, 1, 1]],
            [5, [2, 1, 1]],
            [2, [2, 1, 1]],
            [7, [1, 2, 4]],
            [0, [1, 2]],
            [0, [3]],
            [10, [3]],
            [3, [0, 1, 1]],
            [5, [1, 0, 1]],
            [5, [0, 0, 1]],
            [1, [1, 0, 1]],
            [5, [0, 0]],
            [0, [0]],
            [5, []],
            [0, []],
            [-1, [1]],
            [-5, [1, 1]],
            [5, [1, -1, 2]],
            [5, [-1]],
            [11, [1, 1, 1, 1]],
            [9, [5, 3, 1]],
            [10, [2, 3, 5]],
            [7, [3, 3, 1]],
            [4, [1, 2, 1, 2]],
            [100, [1, 2, 3]],
            [1, [1, 1, 1]],
            [2, [1, 1, 1]],
            [8, [1, 3]],
            [5, [3, 1]],
            [6, [1, 1, 4]],
            [7, [2, 2, 2, 1]],
            [1, [0, 1, 0, 1]],
        ]
        while len(out) < n:
            k = rng.randint(1, 5)
            weights = [rng.choice([0, 1, 1, 2, 3, rng.randint(1, 6)]) for _ in range(k)]
            if rng.random() < 0.6:
                weights = [w or 1 for w in weights]
            if rng.random() < 0.03:
                weights[0] = -1
            cents = rng.choice([rng.randint(0, 12), rng.randint(0, 60), rng.randint(0, 1000)])
            if rng.random() < 0.03:
                cents = -cents - 1
            out.append([cents, weights])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_int(args[0]) and is_int_list(args[1])
