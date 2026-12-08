"""Families over parsing and validating strings: page selections, range strings, IPv4 addresses, CSV lines, query
strings, glob patterns, byte sizes and clock times."""

from __future__ import annotations

from ..core import Family, arity, is_int, is_int_list, is_str, src

BACKSLASH = "\\"


class ParseRanges(Family):
    name = "parse_ranges"
    entry = "parse_ranges"
    aliases = {"parse_ranges": ["expand_ranges", "parse_page_ranges", "parse_selection", "pages_from_spec"]}

    def sample_params(self, rng):
        return {
            "desc": rng.choice(["raise", "expand", "skip"]),
            "dups": rng.choice(["keep", "drop"]),
            "spaces": rng.random() < 0.5,
        }

    def signature(self, p):
        return "def parse_ranges(spec: str, count: int) -> list[int]"

    def doc(self, p):
        spaces = (
            "Spaces may appear before or after any number and are ignored, but not inside a number ('1 2' is "
            "an error); a `spec` that is empty or only spaces gives []."
            if p["spaces"]
            else "No spaces are allowed anywhere; an empty `spec` gives []."
        )
        down = {
            "raise": "A range N-M with N > M raises ValueError.",
            "expand": "A range N-M with N > M counts down: N, N-1, ..., M.",
            "skip": "A range N-M with N > M names no pages, though both its numbers must still be from 1 to `count`.",
        }[p["desc"]]
        dups = (
            "A page named more than once is listed each time it is named."
            if p["dups"] == "keep"
            else "A page named more than once is listed only once, at the place where it is first named."
        )
        return (
            "Expand a page selection such as '1-3,5' into the list of the pages it names. `spec` is a string of "
            "at most 40 printable ASCII characters, and `count`, an integer from 0 to 200, is the number of "
            "pages, numbered 1 to `count`. `spec` is a list of items separated by commas. Each item is a number "
            "N or a range N-M, where a number is one or more ASCII digits read in decimal (leading zeros "
            f"allowed: '03' is 3). {spaces} A range N-M with N <= M names N, N+1, ..., M, both ends included. "
            f"{down} Return the pages in the order their items appear, each range in the order just given. "
            f"{dups} Raise ValueError if any item is not of that form (an empty item, as in '1,,2' or '1,', "
            "included) or if any number is below 1 or above `count`."
        )

    _TEMPLATE = """
        def parse_ranges(spec, count):
            text = @TEXT@
            if text == "":
                return []
            out = []
            for item in text.split(","):
                ends = item.split("-")
                if len(ends) > 2:
                    raise ValueError("bad item: " + item)
                nums = []
                for end in ends:
                    @STRIP@
                    if end == "" or any(c not in "0123456789" for c in end):
                        raise ValueError("bad number: " + item)
                    n = int(end)
                    if @BOUNDS@:
                        raise ValueError("no such page: " + item)
                    nums.append(n)
                first, last = nums[0], nums[-1]
                if first <= last:
                    run = list(@UP@)
                else:
                    @DOWN@
                for n in run:
                    @ADD@
            return out
        """

    def _build(self, p, **edit):
        parts = {
            "TEXT": 'spec.strip(" ")' if p["spaces"] else "spec",
            "STRIP": 'end = end.strip(" ")' if p["spaces"] else "pass",
            "BOUNDS": "n < 1 or n > count",
            "UP": "range(first, last + 1)",
            "DOWN": {
                "raise": 'raise ValueError("descending range: " + item)',
                "expand": "run = list(range(first, last - 1, -1))",
                "skip": "run = []",
            }[p["desc"]],
            "ADD": "out.append(n)" if p["dups"] == "keep" else "if n not in out:\n    out.append(n)",
        }
        return src(self._TEMPLATE, **{**parts, **edit})

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        sp = " *" if p["spaces"] else ""
        down = {"raise": 'raise ValueError("descending")', "expand": "pass", "skip": "continue"}[p["desc"]]
        add = "pages.append(n)" if p["dups"] == "keep" else "if n not in seen:\n    seen.add(n)\n    pages.append(n)"
        return [
            src(
                """
            import re

            def parse_ranges(spec, count):
                if re.fullmatch(@BLANK@, spec):
                    return []
                pages, seen = [], set()
                for item in spec.split(","):
                    m = re.fullmatch(@ITEM@, item)
                    if m is None:
                        raise ValueError(item)
                    a = int(m.group(1))
                    b = a if m.group(2) is None else int(m.group(2))
                    if not (1 <= a <= count and 1 <= b <= count):
                        raise ValueError(item)
                    step = 1 if a <= b else -1
                    if step < 0:
                        @DOWN@
                    for n in range(a, b + step, step):
                        @ADD@
                return pages
            """,
                BLANK=repr(sp),
                ITEM=repr(f"{sp}([0-9]+){sp}(?:-{sp}([0-9]+){sp})?"),
                DOWN=down,
                ADD=add,
            )
        ]

    def misreadings(self, p):
        other = {"raise": "expand", "expand": "raise", "skip": "raise"}[p["desc"]]
        return [
            ("descending-rule", self.reference(dict(p, desc=other))),
            ("descending-ascends", self._build(p, DOWN="run = list(range(last, first + 1))")),
            ("duplicates-rule", self.reference(dict(p, dups="drop" if p["dups"] == "keep" else "keep"))),
            ("spaces-rule", self.reference(dict(p, spaces=not p["spaces"]))),
            ("end-exclusive", self._build(p, UP="range(first, last)")),
            ("zero-based-pages", self._build(p, BOUNDS="n < 0 or n >= count")),
        ]

    def inputs(self, rng, p, n):
        out = [
            ["", 5],
            [" ", 5],
            ["1", 1],
            ["1", 0],
            ["0", 5],
            ["6", 5],
            ["5", 5],
            ["1-3", 5],
            ["3-1", 5],
            ["2-2", 5],
            ["1-3,2", 5],
            ["2,2", 3],
            ["1, 3", 5],
            [" 1 - 3 ", 5],
            ["1 2", 5],
            ["1,,2", 5],
            ["1,", 5],
            [",1", 5],
            ["-3", 5],
            ["3-", 5],
            ["1-2-3", 5],
            ["03", 5],
            ["1-4,4-1", 4],
            ["x", 5],
            ["1;2", 5],
            ["4-6", 5],
            ["3,1", 3],
            ["3-1,2", 4],
            ["1-3, 2-4", 6],
            ["0-2", 5],
            ["2-0", 5],
            ["5-5", 4],
            ["1-4", 4],
            ["4-1", 4],
        ]
        while len(out) < n:
            count = rng.choice([0, 1, 2, 3, 5, 5, 8, 10, 12])
            items = []
            for _ in range(rng.randint(1, 4)):
                a = rng.randint(1, max(count, 1)) if rng.random() < 0.85 else rng.choice([0, count + 1])
                if rng.random() < 0.5:
                    b = max(0, a + rng.randint(-3, 4)) if rng.random() < 0.9 else count + 1
                    items.append(f"{a}-{b}")
                else:
                    items.append(str(a))
            spec = rng.choice([",", ",", ",", ", ", " , "]).join(items)
            r = rng.random()
            if r < 0.08:
                spec = " " + spec + " "
            elif r < 0.12:
                spec += ","
            elif r < 0.15:
                spec = spec.replace("-", " - ")
            out.append([spec, count])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_str(args[0], 40) and is_int(args[1], 0, 200)


class CompressRanges(Family):
    name = "compress_ranges"
    entry = "compress_ranges"
    aliases = {"compress_ranges": ["format_ranges", "collapse_runs", "ranges_to_text", "summarize_ranges"]}

    def sample_params(self, rng):
        return {
            "min_run": rng.choice([2, 3]),
            "order": rng.choice(["sort", "given", "strict"]),
            "sep": rng.choice([",", ", "]),
        }

    def signature(self, p):
        return "def compress_ranges(values: list[int]) -> str"

    def doc(self, p):
        k, sep = p["min_run"], p["sep"]
        runs = "maximal stretches of adjacent elements in which each element is exactly 1 more than the one before it"
        order = {
            "sort": (
                "First sort the numbers in increasing order and remove duplicates, then split them into runs: "
                "maximal stretches of consecutive integers."
            ),
            "given": (
                f"Keep the numbers in the order given, duplicates included, and split them into runs: {runs} "
                "(so [3, 4, 4, 5] has the runs [3, 4] and [4, 5], and [2, 1] has the runs [2] and [1])."
            ),
            "strict": (
                "Raise ValueError unless the numbers are strictly increasing, each greater than the one "
                f"before (an empty or one-element list is). Split them into runs: {runs}."
            ),
        }[p["order"]]
        sep_words = "a comma and one space (', ')" if sep == ", " else "a comma alone (',', no space)"
        short = "4-5" if k == 2 else "4" + sep + "5"
        return (
            "Write `values` as a compact range string. `values` is a list of at most 20 integers, each from 0 "
            f"to 999. {order} A run of {k} or more numbers is written as its first and last number joined by "
            f"'-', and a run of fewer than {k} numbers as each of its numbers separately (so the run [4, 5, 6] "
            f"gives '4-6' and the run [4, 5] gives '{short}'). Join all these pieces, in order, with "
            f"{sep_words}; there are no other spaces. An empty list gives ''."
        )

    _TEMPLATE = """
        def compress_ranges(values):
            @PREP@
            runs = []
            for v in vals:
                if runs and @NEXT@:
                    runs[-1].append(v)
                else:
                    runs.append([v])
            pieces = []
            for run in runs:
                if len(run) >= @MIN@:
                    pieces.append(str(run[0]) + "-" + str(run[-1]))
                else:
                    pieces.extend(str(v) for v in run)
            return @SEP@.join(pieces)
        """

    @staticmethod
    def _strict(cmp):
        return (
            "for a, b in zip(values, values[1:]):\n    if a " + cmp + " b:\n"
            '        raise ValueError("values must be strictly increasing")\nvals = list(values)'
        )

    def _build(self, p, **edit):
        prep = {"sort": "vals = sorted(set(values))", "given": "vals = list(values)", "strict": self._strict(">=")}[
            p["order"]
        ]
        parts = {"PREP": prep, "NEXT": "v == runs[-1][-1] + 1", "MIN": str(p["min_run"]), "SEP": repr(p["sep"])}
        return src(self._TEMPLATE, **{**parts, **edit})

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        prep = {
            "sort": "vals = sorted({*values})",
            "given": "vals = values[:]",
            "strict": (
                "if any(b <= a for a, b in zip(values, values[1:])):\n"
                '    raise ValueError("not increasing")\nvals = values[:]'
            ),
        }[p["order"]]
        return [
            src(
                """
            from itertools import groupby

            def compress_ranges(values):
                @PREP@
                pieces = []
                for _, group in groupby(enumerate(vals), key=lambda pair: pair[1] - pair[0]):
                    run = [v for _, v in group]
                    if len(run) < @MIN@:
                        pieces += [str(v) for v in run]
                    else:
                        pieces.append(f"{run[0]}-{run[-1]}")
                return @SEP@.join(pieces)
            """,
                PREP=prep,
                MIN=str(p["min_run"]),
                SEP=repr(p["sep"]),
            )
        ]

    def misreadings(self, p):
        out = [
            ("min-run", self.reference(dict(p, min_run=5 - p["min_run"]))),
            ("separator", self.reference(dict(p, sep=", " if p["sep"] == "," else ","))),
        ]
        if p["order"] == "sort":
            out += [
                ("keeps-order", self.reference(dict(p, order="given"))),
                ("keeps-duplicates", self._build(p, PREP="vals = sorted(values)")),
            ]
        elif p["order"] == "given":
            out += [
                ("sorts", self.reference(dict(p, order="sort"))),
                ("descending-runs", self._build(p, NEXT="abs(v - runs[-1][-1]) == 1")),
                ("duplicates-join-runs", self._build(p, NEXT="v - runs[-1][-1] in (0, 1)")),
            ]
        else:
            out += [
                ("allows-equal", self._build(p, PREP=self._strict(">"))),
                ("sorts-instead", self.reference(dict(p, order="sort"))),
            ]
        return out

    def inputs(self, rng, p, n):
        out = [
            [[]],
            [[5]],
            [[0]],
            [[1, 2]],
            [[1, 2, 3]],
            [[1, 3]],
            [[1, 2, 3, 5]],
            [[1, 2, 4, 5, 6]],
            [[3, 2, 1]],
            [[2, 1]],
            [[1, 1]],
            [[1, 1, 2]],
            [[3, 4, 4, 5]],
            [[5, 6, 7, 6, 7]],
            [[0, 1, 2, 999]],
            [[9, 10, 11]],
            [[7, 1, 2, 3]],
            [[4, 5, 1, 2]],
            [[998, 999]],
            [[1, 2, 3, 4, 8, 9]],
            [[2, 4, 6]],
            [[1, 2, 2, 3]],
        ]
        while len(out) < n:
            vals, v = [], rng.randint(0, 20)
            for _ in range(rng.randint(1, 4)):
                k = rng.choice([1, 1, 2, 2, 3, 4])
                vals += list(range(v, v + k))
                v += k + rng.choice([1, 1, 2, 5])
            r = rng.random()
            if r < 0.2:
                vals.insert(rng.randrange(len(vals) + 1), rng.choice(vals))
            elif r < 0.35:
                rng.shuffle(vals)
            elif r < 0.45:
                vals.reverse()
            out.append([vals[:20]])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_int_list(args[0], 20, 0, 999)


class Ipv4Ok(Family):
    name = "ipv4_ok"
    entry = "ipv4_ok"
    aliases = {"ipv4_ok": ["is_ipv4", "valid_ipv4", "check_ipv4", "is_dotted_quad"]}

    def sample_params(self, rng):
        return {"zeros": rng.choice(["allow", "reject"]), "prefix": rng.choice(["none", "optional", "required"])}

    def signature(self, p):
        return "def ipv4_ok(addr: str) -> bool"

    def doc(self, p):
        has = p["prefix"] != "none"
        length = (
            "a '/' and then a prefix length: one or two digits with a value of at most 32 (so '/0' and '/32' "
            "are valid, '/33' and a bare '/' are not)"
        )
        prefix = {
            "none": "Nothing may follow the fourth octet, so '1.2.3.4/24' is invalid.",
            "optional": f"The fourth octet may be followed by {length}; without a '/' the address alone is valid too.",
            "required": f"The fourth octet must be followed by {length}; '1.2.3.4' alone is invalid.",
        }
        where = "every octet and in the prefix length" if has else "every octet"
        if p["zeros"] == "allow":
            zeros = f"Leading zeros are allowed in {where}: '010' is a valid octet with value 10" + (
                ", and '/08' a valid prefix length." if has else "."
            )
        else:
            subject = "No octet and no prefix length" if has else "No octet"
            zeros = (
                f"{subject} may have a leading zero: a number of two or more digits must not start with '0', "
                "so '0' is a valid octet but '00' and '010' are not"
                + (", and '/08' is not a valid prefix length." if has else ".")
            )
        return (
            "Return True if `addr` is a valid IPv4 address under the rules below, else False; never raise. "
            "`addr` may be any string of at most 40 characters, including non-ASCII ones. The address is four "
            "octets separated by single '.' characters, with nothing else before, between or after them unless "
            "a rule below allows it (no spaces, no signs). Each octet is one to three digits with a decimal "
            "value of at most 255, and only the ASCII characters 0-9 count as digits: any other character, "
            f"including a non-ASCII digit, makes `addr` invalid. {prefix[p['prefix']]} {zeros}"
        )

    _TEMPLATE = """
        def ipv4_ok(addr):
            def number(part, width, top):
                if @WIDTH@:
                    return False
                @DIGITS@
                @ZERO@
                return @TOP@

            host = addr
            @PREFIX@
            parts = host.split(".")
            return len(parts) == 4 and all(number(part, 3, 255) for part in parts)
        """

    def _build(self, p, **edit):
        split = 'host, bits = addr.split("/", 1)\nif not number(bits, 2, 32):\n    return False'
        prefix = {
            "none": "pass",
            "optional": 'if "/" in addr:\n    ' + split.replace("\n", "\n    "),
            "required": 'if "/" not in addr:\n    return False\n' + split,
        }[p["prefix"]]
        parts = {
            "WIDTH": "len(part) < 1 or len(part) > width",
            "DIGITS": 'if any(c not in "0123456789" for c in part):\n    return False',
            "ZERO": ('if len(part) > 1 and part[0] == "0":\n    return False' if p["zeros"] == "reject" else "pass"),
            "TOP": "int(part) <= top",
            "PREFIX": prefix,
        }
        return src(self._TEMPLATE, **{**parts, **edit})

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        octet = "[0-9]{1,3}" if p["zeros"] == "allow" else "0|[1-9][0-9]{0,2}"
        bits = "[0-9]{1,2}" if p["zeros"] == "allow" else "0|[1-9][0-9]?"
        tail = {"none": "", "optional": f"(?:/({bits}))?", "required": f"/({bits})"}[p["prefix"]]
        pattern = "\\.".join([f"({octet})"] * 4) + tail
        return [
            src(
                """
            import re

            def ipv4_ok(addr):
                m = re.fullmatch(@PATTERN@, addr)
                if m is None:
                    return False
                groups = m.groups()
                if any(int(g) > 255 for g in groups[:4]):
                    return False
                return all(int(g) <= 32 for g in groups[4:] if g is not None)
            """,
                PATTERN=repr(pattern),
            )
        ]

    def misreadings(self, p):
        other = {"none": "optional", "optional": "none", "required": "optional"}[p["prefix"]]
        out = [
            ("unicode-digits", self._build(p, DIGITS="if not part.isdigit():\n    return False")),
            ("zeros-rule", self.reference(dict(p, zeros="reject" if p["zeros"] == "allow" else "allow"))),
            ("prefix-rule", self.reference(dict(p, prefix=other))),
            ("int-parse", self._build(p, DIGITS="try:\n    int(part)\nexcept ValueError:\n    return False")),
            ("max-exclusive", self._build(p, TOP="int(part) < top")),
        ]
        if p["zeros"] == "allow":
            out.append(("no-length-limit", self._build(p, WIDTH="len(part) < 1")))
        return out

    def inputs(self, rng, p, n):
        fixed = [
            "1.2.3.4",
            "0.0.0.0",
            "255.255.255.255",
            "256.1.1.1",
            "1.2.3.255",
            "1.2.3.256",
            "1.2.3",
            "1.2.3.4.5",
            "",
            "1..3.4",
            ".1.2.3",
            "1.2.3.4.",
            "01.2.3.4",
            "1.2.3.04",
            "1.2.3.00",
            "001.2.3.4",
            "0001.2.3.4",
            "1.2.3.0255",
            "1.2.3.4/0",
            "1.2.3.4/32",
            "1.2.3.4/33",
            "1.2.3.4/08",
            "1.2.3.4/00",
            "1.2.3.4/",
            "1.2.3.4/024",
            "1.2.3.4/24/8",
            "/24",
            " 1.2.3.4",
            "1.2.3.4 ",
            "+1.2.3.4",
            "1.2.3.-0",
            "1_0.2.3.4",
            "\u0661.2.3.4",
            "1.2.3.\u0664",
            "1.2.3.\u00b2",
            "\uff11.2.3.4",
            "192.168.0.1",
            "10.0.0.255/24",
            "1.2.3.4\n",
            "a.b.c.d",
            "1.2.3.4/3x",
            "1.2.3.4/+8",
            "1.2.3.4/ 8",
            "1.2.3.4/\u0668",
            "1.2.3.4/032",
        ]
        out = [[s] for s in fixed]
        octets = [
            "0",
            "1",
            "9",
            "10",
            "99",
            "100",
            "199",
            "200",
            "249",
            "250",
            "255",
            "256",
            "300",
            "999",
            "00",
            "01",
            "010",
            "099",
            "0255",
            "007",
        ]
        prefixes = ["", "", "", "/0", "/8", "/24", "/32", "/33", "/08", "/00", "/", "/100"]
        odd = ["\u0663", "\u00b2", "\uff15", " ", "+", "-", "_"]
        while len(out) < n:
            parts = [rng.choice(octets[:11]) if rng.random() < 0.75 else rng.choice(octets) for _ in range(4)]
            if rng.random() < 0.08:
                parts = parts[: rng.choice([3, 5])] if len(parts) == 4 else parts
                parts += [rng.choice(octets[:5])] * (5 - len(parts)) if len(parts) == 3 and rng.random() < 0.5 else []
            addr = ".".join(parts) + rng.choice(prefixes)
            if rng.random() < 0.12:
                i = rng.randrange(len(addr) + 1)
                addr = addr[:i] + rng.choice(odd) + addr[i + 1 :]
            out.append([addr])
        return out

    def valid(self, p, args):
        return arity(args, 1) and isinstance(args[0], str) and len(args[0]) <= 40


class SplitCsvLine(Family):
    name = "split_csv_line"
    entry = "split_csv_line"
    aliases = {"split_csv_line": ["parse_csv_line", "csv_fields", "split_fields", "split_record"]}

    def sample_params(self, rng):
        return {
            "quote": rng.choice(['"', "'"]),
            "escape": rng.choice(["double", "backslash"]),
            "trim": rng.random() < 0.5,
        }

    def signature(self, p):
        return "def split_csv_line(line: str) -> list[str]"

    def doc(self, p):
        qname, other = ('the double quote (")', "the single quote (')")
        if p["quote"] == "'":
            qname, other = other, qname
        if p["escape"] == "double":
            esc = (
                "Inside it, reading from left to right, a quote character immediately followed by another quote "
                "character stands for one literal quote character (the two are read together), and any other "
                "quote character closes the field. A backslash is an ordinary character everywhere."
            )
        else:
            esc = (
                "Inside it, a backslash makes the next character literal, whatever it is, and is itself dropped, "
                "so a backslash before a quote character gives a quote that does not close the field (a backslash "
                "as the last character of `line` leaves the field unclosed); any other quote character closes the "
                "field. Outside quoted fields a backslash is an ordinary character."
            )
        if p["trim"]:
            start, after = "first character other than spaces", "anything other than spaces"
            around = " Spaces before the opening quote or after the closing quote are ignored."
            plain = "its value is its text with spaces removed from both ends"
        else:
            start, after, around = "first character", "anything", ""
            plain = "its value is its text exactly as written, spaces included"
        return (
            "Split `line`, a row of comma-separated values, into its fields and return them as a list of "
            "strings. `line` is a string of at most 60 printable ASCII characters. The quote character is "
            f"{qname}; {other} is an ordinary character. A comma inside a quoted field belongs to it; every "
            "other comma ends a field, so there is always one more field than such commas (an empty `line` "
            f"gives one empty field). A field whose {start} is the quote character is quoted: it runs from that "
            "opening quote to its closing quote, and its value is the text between them, kept exactly, commas "
            f"and spaces included. {esc}{around} Any other field is unquoted: {plain}. Raise ValueError if a "
            f"quoted field has no closing quote, if {after} comes between a closing quote and the next comma or "
            "the end of `line`, or if an unquoted field contains the quote character."
        )

    _TEMPLATE = """
        def split_csv_line(line):
            fields = []
            value = ""
            state = "start"
            for ch in line:
                if state == "quoted":
                    if ch == @Q@:
                        state = "closing"
                    @ESCAPE@
                    else:
                        value += ch
                elif state == "escaped":
                    value += ch
                    state = "quoted"
                elif state == "closing" and ch == @Q@ and @DOUBLED@:
                    value += ch
                    state = "quoted"
                elif ch == ",":
                    fields.append(@FIELD@)
                    value = ""
                    state = "start"
                elif state in ("closing", "after"):
                    if ch == " " and @TRIM@:
                        state = "after"
                    else:
                        @AFTER@
                elif ch == @Q@ and state == "start":
                    value = ""
                    state = "quoted"
                elif ch == @Q@:
                    @MID@
                else:
                    value += ch
                    if ch != " " or not @TRIM@:
                        state = "plain"
            if state in ("quoted", "escaped"):
                @UNCLOSED@
            fields.append(@FIELD@)
            return fields
        """

    def _build(self, p, **edit):
        parts = {
            "Q": repr(p["quote"]),
            "ESCAPE": (
                "" if p["escape"] == "double" else "elif ch == " + repr(BACKSLASH) + ':\n    state = "escaped"'
            ),
            "DOUBLED": str(p["escape"] == "double"),
            "TRIM": str(p["trim"]),
            "FIELD": 'value if state in ("closing", "after") else ' + ('value.strip(" ")' if p["trim"] else "value"),
            "AFTER": 'raise ValueError("text after a closing quote")',
            "MID": 'raise ValueError("quote inside an unquoted field")',
            "UNCLOSED": 'raise ValueError("no closing quote")',
        }
        return src(self._TEMPLATE, **{**parts, **edit})

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        q = p["quote"]
        sp = " *" if p["trim"] else ""
        if p["escape"] == "double":
            body = "(?:[^" + q + "]|" + q + q + ")*"
            unescape = "value = m.group(1).replace(" + repr(q + q) + ", " + repr(q) + ")"
        else:
            body = "(?:[^" + q + "\\\\]|\\\\.)*"
            unescape = r'value = re.sub(r"\\(.)", r"\1", m.group(1))'
        return [
            src(
                """
            import re

            def split_csv_line(line):
                quoted = re.compile(@PATTERN@)
                fields = []
                pos = 0
                while True:
                    m = quoted.match(line, pos)
                    if m is not None:
                        @UNESCAPE@
                        pos = m.end()
                        if pos < len(line) and line[pos] != ",":
                            raise ValueError("text after the closing quote")
                    else:
                        end = line.find(",", pos)
                        if end < 0:
                            end = len(line)
                        text = line[pos:end]
                        if @Q@ in text:
                            raise ValueError("stray quote")
                        value = @PLAIN@
                        pos = end
                    fields.append(value)
                    if pos >= len(line):
                        return fields
                    pos += 1
            """,
                PATTERN=repr(sp + q + "(" + body + ")" + q + sp),
                UNESCAPE=unescape,
                Q=repr(q),
                PLAIN='text.strip(" ")' if p["trim"] else "text",
            )
        ]

    def misreadings(self, p):
        out = [
            ("escape-rule", self.reference(dict(p, escape="backslash" if p["escape"] == "double" else "double"))),
            ("trim-rule", self.reference(dict(p, trim=not p["trim"]))),
            ("unclosed-quote-kept", self._build(p, UNCLOSED="pass")),
            ("stray-quote-literal", self._build(p, MID="value += ch")),
            ("text-after-quote-kept", self._build(p, AFTER="value += ch")),
        ]
        if p["trim"]:
            out.append(("trims-quoted", self._build(p, FIELD='value.strip(" ")')))
        elif p["quote"] == "'":
            out.append(("double-quote-char", self.reference(dict(p, quote='"'))))
        else:
            out.append(
                (
                    "empty-line-no-fields",
                    self.reference(p).replace(
                        "    fields = []\n", '    if line == "":\n        return []\n    fields = []\n', 1
                    ),
                )
            )
        return out

    def inputs(self, rng, p, n):
        fixed = [
            "",
            ",",
            "a",
            "a,b",
            "a,",
            ",a",
            " a , b ",
            '"a"',
            '"a,b",c',
            '"a""b"',
            '"a\\"b"',
            '""',
            '""""',
            '"""',
            '"a',
            'a"b',
            '"a"b',
            '"a" ,b',
            ' "a",b',
            '"a" "b"',
            '"a\\',
            '"\\\\"',
            "a\\b",
            '"a", "b"',
            '" a "',
            "'a'",
            "x,'y,z'",
            '"a"",b',
            "a,,b",
            " , ",
            '"a\\,b",c',
            '"",""',
            'ab"',
            '"x\\""',
            '"it\'s",ok',
            "'a''b'",
            '"a\\\\",b',
            '"a\\"",b',
        ]
        out = [[self._swap(s, p)] for s in fixed]
        q = p["quote"]
        plain = ["a", "bc", " d ", "", "x y", " ", "1", "\\", "o'k", 'say"']
        quoted = ["a", "a,b", " c ", "", "x" + q + q + "y", "x\\" + q + "y", "\\\\", "p,q,r"]
        while len(out) < n:
            fields = []
            for _ in range(rng.randint(1, 4)):
                if rng.random() < 0.45:
                    pad = rng.choice(["", "", " "])
                    fields.append(pad + q + rng.choice(quoted) + q + rng.choice(["", "", " "]))
                else:
                    fields.append(rng.choice(plain))
            line = ",".join(fields)
            r = rng.random()
            if r < 0.06:
                line += q
            elif r < 0.1:
                line = q + line
            out.append([line])
        return out

    @staticmethod
    def _swap(s, p):
        if p["quote"] == '"':
            return s
        return s.replace('"', "\0").replace("'", '"').replace("\0", "'")

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0], 60)


class ParseQuery(Family):
    name = "parse_query"
    entry = "parse_query"
    aliases = {"parse_query": ["query_params", "query_to_dict", "parse_query_string", "decode_query"]}

    def sample_params(self, rng):
        return {
            "repeat": rng.choice(["first", "last", "list", "multi"]),
            "blank": rng.choice(["keep", "drop"]),
            "plus": rng.random() < 0.5,
        }

    def signature(self, p):
        ret = {
            "first": "dict[str, str]",
            "last": "dict[str, str]",
            "list": "dict[str, list[str]]",
            "multi": "dict[str, str | list[str]]",
        }[p["repeat"]]
        return f"def parse_query(query: str) -> {ret}"

    def doc(self, p):
        plus = "In keys and values, each '+' then becomes a space." if p["plus"] else "'+' is an ordinary character."
        blank = (
            "A pair whose value is empty is kept, with the value ''."
            if p["blank"] == "keep"
            else "A pair whose value is empty (as in 'b=' or 'b') is ignored and counts for nothing below."
        )
        repeat = {
            "first": "If a key appears in more than one pair, the first of them gives its value; every value in "
            "the result is a string.",
            "last": "If a key appears in more than one pair, the last of them gives its value; every value in "
            "the result is a string.",
            "list": "Every key maps to the list of its values in the order its pairs appear, even a key that "
            "appears in only one pair.",
            "multi": "A key that appears in exactly one pair maps to its value, a string; a key that appears in "
            "two or more pairs maps to the list of their values, in the order the pairs appear.",
        }[p["repeat"]]
        return (
            "Parse `query`, the part of a URL after the '?', into a dict. `query` is a string of at "
            "most 60 printable ASCII characters. Split it on '&' into pairs, skipping empty pieces (so '&a=1&&' "
            "holds one pair). The key of a pair is its text before the first '=' and the value is everything "
            "after that '=' (further '=' characters included); a pair with no '=' is all key, with the value "
            f"''. {plus} There is no percent-decoding: '%' is an ordinary character. Raise ValueError if any "
            f"pair has an empty key, as in '=1' or '=' (whatever its value). {blank} Keys are case-sensitive. "
            f"{repeat}"
        )

    _TEMPLATE = """
        def parse_query(query):
            pairs = []
            for piece in query.split("&"):
                if piece == "":
                    continue
                @SPLIT@
                @PLUS@
                if key == "":
                    @EMPTY_KEY@
                @BLANK@
                pairs.append([key, value])
            out = {}
            @COLLECT@
            return out
        """

    def _build(self, p, **edit):
        collect = {
            "first": "for key, value in pairs:\n    if key not in out:\n        out[key] = value",
            "last": "for key, value in pairs:\n    out[key] = value",
            "list": "for key, value in pairs:\n    out.setdefault(key, []).append(value)",
            "multi": (
                "for key, value in pairs:\n    out.setdefault(key, []).append(value)\nfor key in out:\n"
                "    if len(out[key]) == 1:\n        out[key] = out[key][0]"
            ),
        }[p["repeat"]]
        parts = {
            "SPLIT": 'key, _, value = piece.partition("=")',
            "PLUS": ('key = key.replace("+", " ")\nvalue = value.replace("+", " ")' if p["plus"] else "pass"),
            "EMPTY_KEY": 'raise ValueError("empty key in: " + piece)',
            "BLANK": 'if value == "":\n    continue' if p["blank"] == "drop" else "pass",
            "COLLECT": collect,
        }
        return src(self._TEMPLATE, **{**parts, **edit})

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        pick = {
            "first": "values[0]",
            "last": "values[-1]",
            "list": "values",
            "multi": "values if len(values) > 1 else values[0]",
        }[p["repeat"]]
        plus = 'key, value = " ".join(key.split("+")), " ".join(value.split("+"))' if p["plus"] else "pass"
        return [
            src(
                """
            import re

            def parse_query(query):
                seen = {}
                for piece in re.findall(r"[^&]+", query):
                    cut = piece.find("=")
                    key, value = (piece, "") if cut < 0 else (piece[:cut], piece[cut + 1:])
                    @PLUS@
                    if not key:
                        raise ValueError("a pair has no key")
                    if @BLANK@:
                        continue
                    seen.setdefault(key, []).append(value)
                return {key: @PICK@ for key, values in seen.items()}
            """,
                PLUS=plus,
                BLANK="not value" if p["blank"] == "drop" else "False",
                PICK=pick,
            )
        ]

    def misreadings(self, p):
        other = {"first": "last", "last": "first", "list": "multi", "multi": "list"}[p["repeat"]]
        out = [
            ("repeat-rule", self.reference(dict(p, repeat=other))),
            ("blank-rule", self.reference(dict(p, blank="drop" if p["blank"] == "keep" else "keep"))),
            ("plus-rule", self.reference(dict(p, plus=not p["plus"]))),
            ("value-ends-at-second-equals", self._build(p, SPLIT='key, value = (piece.split("=") + [""])[:2]')),
            ("ignores-empty-key", self._build(p, EMPTY_KEY="continue")),
        ]
        if p["blank"] == "keep":
            out.append(
                (
                    "no-equals-ignored",
                    self._build(p, SPLIT='key, sep, value = piece.partition("=")\nif sep == "":\n    continue'),
                )
            )
        else:
            out.append(("keeps-empty-key", self._build(p, EMPTY_KEY="pass")))
        return out

    def inputs(self, rng, p, n):
        fixed = [
            "",
            "a=1",
            "a=1&b=2",
            "a=1&a=2",
            "a=1&b=&a=2",
            "a",
            "a&a=1",
            "b=",
            "=1",
            "=",
            "&",
            "&&a=1&",
            "a=b=c",
            "a+b=c+d",
            "a=%20",
            "a=1&a=1&a=1",
            "+=1",
            "a=+",
            "x=1&y&x=",
            "k=&k=v",
            "k=v&k=",
            "a=1&A=2",
            "a==",
            "q=a+b&q=c",
            "a=1&&a=2",
            "%=+",
            "a=1&a=2&a=3",
            "k&k",
            "=x&=y&z=1",
        ]
        out = [[s] for s in fixed]
        keys = ["a", "a", "b", "k", "x+y", "", "a b"]
        values = ["", "", "1", "2", "v", "a+b", "x=y", "%41", "+"]
        while len(out) < n:
            pieces = []
            for _ in range(rng.randint(0, 5)):
                r = rng.random()
                if r < 0.12:
                    pieces.append(rng.choice(keys))
                elif r < 0.18:
                    pieces.append("")
                else:
                    pieces.append(rng.choice(keys) + "=" + rng.choice(values))
            out.append(["&".join(pieces)])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0], 60)


class GlobMatch(Family):
    name = "glob_match"
    entry = "glob_match"
    aliases = {"glob_match": ["matches_glob", "wildcard_match", "match_pattern", "glob_ok"]}

    def sample_params(self, rng):
        return {"slash": rng.random() < 0.5, "case": rng.random() < 0.5, "classes": rng.random() < 0.5}

    def signature(self, p):
        return "def glob_match(pattern: str, name: str) -> bool"

    def doc(self, p):
        if p["slash"]:
            slash = "Both may match '/' like any other character."
        else:
            slash = "Neither ever matches '/': a '/' in `name` must be matched by a '/' in `pattern`" + (
                " or by a class that lists it." if p["classes"] else "."
            )
        classes = (
            "A '[' starts a class, which ends at the next ']' and matches exactly one character that is "
            "listed between the brackets. Inside a class every character is literal, including '*', '?', "
            "'[' and '-' (there are no ranges and no negation). Raise ValueError if a '[' has no ']' after it "
            "or if a class is empty ('[]'). A ']' outside a class matches itself."
            if p["classes"]
            else "'[' and ']' are ordinary characters."
        )
        case = (
            "Matching is case-sensitive."
            if p["case"]
            else "ASCII letters match regardless of case ('A' matches 'a'"
            + (", inside a class too" if p["classes"] else "")
            + "); all other characters "
            "must be equal."
        )
        return (
            "Return True if all of `name` matches all of `pattern`, else False. `pattern` is a string of at "
            "most 20 and `name` a string of at most 30 printable ASCII characters. In `pattern`, '*' matches "
            "any sequence of characters, including the empty one, and '?' matches exactly one character. "
            f"{slash} Several '*' in a row mean the same as one. {classes} Every other character of `pattern` "
            f"matches only itself; there is no escape character, so a backslash is ordinary. {case}"
        )

    _TEMPLATE = """
        def glob_match(pattern, name):
            tokens = []
            group = None
            for ch in pattern:
                if group is not None:
                    if ch == "]":
                        if group == "":
                            raise ValueError("empty class")
                        tokens.append(["set", group])
                        group = None
                    else:
                        group += ch
                elif ch == "[" and @CLASSES@:
                    group = ""
                elif ch == "*":
                    tokens.append(["star", ""])
                elif ch == "?":
                    tokens.append(["one", ""])
                else:
                    tokens.append(["set", ch])
            if group is not None:
                raise ValueError("no ']' closes a class")
            n = len(name)
            ok = [True] + [False] * n
            for kind, chars in tokens:
                if kind == "star":
                    new = @STAR_INIT@
                    for j in range(1, n + 1):
                        if @STAR_PREV@ and @FREE@:
                            new[j] = True
                else:
                    new = [False] * (n + 1)
                    for j in range(1, n + 1):
                        c = name[j - 1]
                        if kind == "one":
                            hit = @FREE_ONE@
                        else:
                            hit = any(@SAME@ for t in chars)
                        new[j] = ok[j - 1] and hit
                ok = new
            return @RESULT@
        """

    def _build(self, p, **edit):
        parts = {
            "CLASSES": str(p["classes"]),
            "STAR_INIT": "list(ok)",
            "STAR_PREV": "new[j - 1]",
            "FREE": "True" if p["slash"] else 'name[j - 1] != "/"',
            "FREE_ONE": "True" if p["slash"] else 'c != "/"',
            "SAME": "t == c" if p["case"] else "t.lower() == c.lower()",
            "RESULT": "ok[n]",
        }
        return src(self._TEMPLATE, **{**parts, **edit})

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        star, one = (".*", ".") if p["slash"] else ("[^/]*", "[^/]")
        return [
            src(
                """
            import re

            def glob_match(pattern, name):
                parts = []
                k = 0
                while k < len(pattern):
                    ch = pattern[k]
                    if ch == "[" and @CLASSES@:
                        close = pattern.find("]", k + 1)
                        if close < 0 or close == k + 1:
                            raise ValueError("bad class")
                        parts.append("[" + "".join(re.escape(c) for c in pattern[k + 1:close]) + "]")
                        k = close + 1
                        continue
                    if ch == "*":
                        if not parts or parts[-1] != @STAR@:
                            parts.append(@STAR@)
                    elif ch == "?":
                        parts.append(@ONE@)
                    else:
                        parts.append(re.escape(ch))
                    k += 1
                flags = re.DOTALL | @FLAGS@
                return re.fullmatch("".join(parts), name, flags) is not None
            """,
                CLASSES=str(p["classes"]),
                STAR=repr(star),
                ONE=repr(one),
                FLAGS="0" if p["case"] else "re.IGNORECASE",
            )
        ]

    def misreadings(self, p):
        out = [
            ("slash-rule", self.reference(dict(p, slash=not p["slash"]))),
            ("case-rule", self.reference(dict(p, case=not p["case"]))),
            ("classes-rule", self.reference(dict(p, classes=not p["classes"]))),
            ("prefix-match", self._build(p, RESULT="any(ok)")),
            ("star-needs-one", self._build(p, STAR_INIT="[False] * (n + 1)", STAR_PREV="(new[j - 1] or ok[j - 1])")),
        ]
        if not p["slash"]:
            out.append(("question-matches-slash", self._build(p, FREE_ONE="True")))
        elif not p["case"]:
            out.append(("folds-pattern-only", self._build(p, SAME="t.lower() == c")))
        return out

    def inputs(self, rng, p, n):
        fixed = [
            ["", ""],
            ["", "a"],
            ["*", ""],
            ["*", "abc"],
            ["?", ""],
            ["?", "a"],
            ["?", "ab"],
            ["a*", "abc"],
            ["*c", "abc"],
            ["a*c", "ac"],
            ["a?c", "abc"],
            ["a?c", "ac"],
            ["*.txt", "notes.txt"],
            ["*.txt", "dir/notes.txt"],
            ["a/*", "a/b"],
            ["a/*", "a/b/c"],
            ["a**", "a/b"],
            ["*", "a/b"],
            ["?", "/"],
            ["a?b", "a/b"],
            ["ABC", "abc"],
            ["a*C", "abc"],
            ["[ab]c", "bc"],
            ["[ab]c", "cc"],
            ["[ab]", "[ab]"],
            ["[]", "x"],
            ["[a", "a"],
            ["a]", "a]"],
            ["[*?]", "*"],
            ["[/]x", "/x"],
            ["[A]", "a"],
            ["*a*", "banana"],
            ["**", ""],
            ["a*b*c", "aXbYc"],
            ["\\*", "\\x"],
            ["[a-c]", "b"],
            ["[a-c]", "-"],
            ["ab", "abc"],
            ["abc", "ab"],
            ["a*", "A/b"],
            ["*/*", "a/b"],
            ["?*", ""],
            ["[", "["],
            ["x[]y", "x[]y"],
        ]
        out = [list(x) for x in fixed]
        alphabet = "ab/.xA"
        while len(out) < n:
            name = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 8)))
            pat = []
            for ch in name:
                r = rng.random()
                if r < 0.15:
                    pat.append("?")
                elif r < 0.3:
                    pat.append("*")
                elif r < 0.38:
                    pat.append("[" + ch + rng.choice(["", "b", "/"]) + "]")
                elif r < 0.45:
                    pat.append(ch.swapcase())
                elif r < 0.5:
                    continue
                else:
                    pat.append(ch)
            if rng.random() < 0.2:
                pat.insert(rng.randrange(len(pat) + 1), rng.choice(["*", "**", "?", "x", "[a"]))
            out.append(["".join(pat)[:20], name])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_str(args[0], 20) and is_str(args[1], 30)


class ParseSize(Family):
    name = "parse_size"
    entry = "parse_size"
    aliases = {"parse_size": ["size_to_bytes", "parse_bytes", "to_byte_count", "byte_size"]}

    def sample_params(self, rng):
        return {
            "short": rng.choice(["decimal", "binary"]),
            "case": rng.choice(["exact", "any"]),
            "space": rng.random() < 0.5,
        }

    def signature(self, p):
        return "def parse_size(text: str) -> int"

    def doc(self, p):
        if p["short"] == "decimal":
            short = (
                "'K' and 'KB' mean 1000 bytes, 'M' and 'MB' 1000000 (1000**2), and 'G' and 'GB' 1000000000 (1000**3)."
            )
        else:
            short = (
                "'K' and 'KB' mean 1024 bytes, 'M' and 'MB' 1048576, and 'G' and 'GB' 1073741824, the same "
                "as 'KiB', 'MiB' and 'GiB'."
            )
        case = (
            "Units must be written exactly as listed, with the same letter case, so 'kb', 'kB' and 'KIB' are errors."
            if p["case"] == "exact"
            else "Units are case-insensitive, so 'kb', 'kB' and 'KIB' are accepted, and 'b' means bytes like 'B'."
        )
        space = (
            "A single space may separate the number from its unit ('10 KB'); a unit must follow that space, "
            "and no other spaces are allowed."
            if p["space"]
            else "No spaces are allowed anywhere."
        )
        return (
            "Parse `text`, a size such as '512', '10K' or '3MiB', into a whole number of bytes. `text` is a "
            "string of at most 20 printable ASCII characters: a number, which is one or more ASCII digits read "
            "in decimal (leading zeros allowed), then an optional unit. A number with no unit is a count of "
            "bytes. The only units are 'B' (one byte), 'K', 'KB', 'KiB', 'M', 'MB', 'MiB', 'G', 'GB' and 'GiB'. "
            "'KiB', 'MiB' and 'GiB' always mean 1024, 1048576 (1024**2) and 1073741824 (1024**3) bytes. "
            f"{short} {case} {space} The result is the number times the size of its unit. Raise ValueError for "
            "anything else, such as an empty `text`, a sign, a decimal point or an unknown unit."
        )

    _TEMPLATE = """
        def parse_size(text):
            units = {@UNITS@}
            n = 0
            for ch in text:
                if ch not in "0123456789":
                    break
                n += 1
            number, unit = text[:n], text[n:]
            if number == "":
                raise ValueError("no number: " + text)
            @SPACE@
            @FOLD@
            if unit not in units:
                raise ValueError("unknown unit: " + unit)
            return int(number) * units[unit]
        """

    @staticmethod
    def _units(p, short=None, long_base="1024", extra=()):
        base = {"decimal": "1000", "binary": "1024"}[short or p["short"]]
        long_suffix = "iB" if p["case"] == "exact" else "IB"
        entries = ['"": 1', '"B": 1']
        for power, letter in enumerate("KMG", start=1):
            size = base if power == 1 else f"{base} ** {power}"
            wide = long_base if power == 1 else f"{long_base} ** {power}"
            entries += [f'"{letter}": {size}', f'"{letter}B": {size}', f'"{letter}{long_suffix}": {wide}']
            for suffix in extra:
                entries.append(f'"{letter}{suffix}": {wide}')
        return ", ".join(entries)

    def _build(self, p, **edit):
        parts = {
            "UNITS": self._units(p),
            "SPACE": ('if unit[:1] == " " and len(unit) > 1:\n    unit = unit[1:]' if p["space"] else "pass"),
            "FOLD": "unit = unit.upper()" if p["case"] == "any" else "pass",
        }
        return src(self._TEMPLATE, **{**parts, **edit})

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        ib = "iB" if p["case"] == "exact" else "IB"
        pattern = "([0-9]+)( ?)([A-Za-z]*)" if p["space"] else "([0-9]+)()([A-Za-z]*)"
        return [
            src(
                """
            import re

            def parse_size(text):
                m = re.fullmatch(@PATTERN@, text)
                if m is None or (m.group(2) and not m.group(3)):
                    raise ValueError(text)
                count, unit = int(m.group(1)), m.group(3)
                @FOLD@
                if unit in ("", "B"):
                    return count
                if unit[0] not in "KMG" or unit[1:] not in ("", "B", @IB@):
                    raise ValueError(unit)
                power = "KMG".index(unit[0]) + 1
                base = 1024 if unit[1:] == @IB@ else @BASE@
                return count * base ** power
            """,
                PATTERN=repr(pattern),
                FOLD="unit = unit.upper()" if p["case"] == "any" else "pass",
                IB=repr(ib),
                BASE="1000" if p["short"] == "decimal" else "1024",
            )
        ]

    def misreadings(self, p):
        out = [
            ("short-units-rule", self.reference(dict(p, short="binary" if p["short"] == "decimal" else "decimal"))),
            ("case-rule", self.reference(dict(p, case="any" if p["case"] == "exact" else "exact"))),
            ("space-rule", self.reference(dict(p, space=not p["space"]))),
            ("accepts-ki", self._build(p, UNITS=self._units(p, extra=("i" if p["case"] == "exact" else "I",)))),
            ("strips-spaces", self.reference(p).replace("    n = 0\n", "    text = text.strip()\n    n = 0\n", 1)),
        ]
        if p["short"] == "decimal":
            out.append(("ib-ignored", self._build(p, UNITS=self._units(p, long_base="1000"))))
        else:
            out.append(
                (
                    "b-suffix-decimal",
                    self._build(
                        p,
                        UNITS=self._units(p)
                        .replace('"KB": 1024', '"KB": 1000')
                        .replace('"MB": 1024 ** 2', '"MB": 1000 ** 2')
                        .replace('"GB": 1024 ** 3', '"GB": 1000 ** 3'),
                    ),
                )
            )
        return out

    def inputs(self, rng, p, n):
        fixed = [
            "512",
            "0",
            "",
            "B",
            "10B",
            "10K",
            "10KB",
            "10KiB",
            "3MiB",
            "3M",
            "2G",
            "1GB",
            "1GiB",
            "10kb",
            "10kB",
            "10Kb",
            "10KIB",
            "10kib",
            "10b",
            "10 KB",
            "10  KB",
            "10 ",
            " 10",
            "10 B",
            "1.5K",
            "-1K",
            "+1K",
            "1_000",
            "10Ki",
            "10T",
            "10KBB",
            "K",
            "007K",
            "10iB",
            "1 0K",
            "2MB",
            "2mb",
            "1 GiB",
            "5 k",
            "10Mi",
            "4g",
        ]
        out = [[s] for s in fixed]
        numbers = ["0", "1", "2", "7", "10", "64", "512", "003"]
        units = [
            "",
            "B",
            "K",
            "KB",
            "KiB",
            "M",
            "MB",
            "MiB",
            "G",
            "GB",
            "GiB",
            "k",
            "kb",
            "kB",
            "Kb",
            "mib",
            "GIB",
            "b",
            "Ki",
            "Mi",
            "T",
            "KBB",
            "iB",
        ]
        while len(out) < n:
            unit = rng.choice(units)
            gap = " " if unit and rng.random() < 0.25 else ""
            text = rng.choice(numbers) + gap + unit
            if rng.random() < 0.06:
                text = rng.choice([" ", "+", "-"]) + text
            out.append([text])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0], 20)


class ParseClock(Family):
    name = "parse_clock"
    entry = "parse_clock"
    aliases = {"parse_clock": ["clock_to_minutes", "time_to_minutes", "parse_time_of_day", "minutes_of_day"]}

    def sample_params(self, rng):
        forms = rng.choice(["24", "12", "both"])
        noon = rng.choice(["1-12", "0-11"]) if forms != "24" else "1-12"
        return {"forms": forms, "zero": rng.choice(["required", "forbidden", "optional"]), "noon": noon}

    def signature(self, p):
        return "def parse_clock(text: str) -> int"

    def doc(self, p):
        def hh(h):
            return f"{h:02d}" if p["zero"] == "required" else str(h)

        sfx = "pm" if p["forms"] == "12" else ""
        h24 = f"the 24-hour form H:MM, with the hour from 0 to 23 ('{hh(7)}:05' is 425, '19:05' is 1145)"
        h12 = (
            "the 12-hour form H:MMam or H:MMpm, with 'am' or 'pm' in lowercase right after the minutes "
            f"('{hh(7)}:05pm' is 1145)"
        )
        forms = {
            "24": f"The only accepted form is {h24}.",
            "12": f"The only accepted form is {h12}.",
            "both": f"Two forms are accepted: {h24}, and {h12}.",
        }[p["forms"]]
        a, b = f"'7:05{sfx}'", f"'07:05{sfx}'"
        zero = {
            "required": f"The hour is always two digits, with a leading zero below 10: {b} is accepted and {a} "
            "is an error.",
            "forbidden": f"The hour never has a leading zero: below 10 it is one digit, so {a} is accepted and "
            f"{b} is an error.",
            "optional": f"The hour is one or two digits, so {a} and {b} are both accepted.",
        }[p["zero"]]
        noon = ""
        if p["forms"] != "24" and p["noon"] == "1-12":
            noon = (
                f" In the 12-hour form the hour is 1 to 12: '12:30am' is 30, '12:30pm' is 750, any other am "
                f"hour counts as written, any other pm hour adds 12 ('{hh(1)}:00pm' is 780), and an hour of 0 "
                "is an error."
            )
        elif p["forms"] != "24":
            noon = (
                f" In the 12-hour form the hour is 0 to 11, as on Japanese clocks: '{hh(0)}:30am' is 30, "
                f"'{hh(0)}:30pm' is 750, an am hour counts as written, a pm hour adds 12 ('11:00pm' is 1380), "
                "and an hour of 12 is an error."
            )
        extra = "'am' or 'pm'" if p["forms"] == "24" else "uppercase 'AM' or 'PM'"
        return (
            "Parse `text`, a time of day, into the number of minutes since midnight, from 0 to 1439. `text` is "
            f"a string of at most 12 printable ASCII characters. {forms} The minutes are always two ASCII "
            f"digits from 00 to 59 after a single ':'. {zero}{noon} Nothing else may appear: no spaces, no "
            f"seconds, no {extra}. Raise ValueError for any string not of an accepted form, including an hour "
            "or minute out of range."
        )

    _TEMPLATE = """
        def parse_clock(text):
            body, suffix = text, ""
            @SUFFIX@
            hour, colon, minute = body.partition(":")
            if colon == "" or @MINUTE_LEN@ or len(hour) < 1 or len(hour) > 2:
                raise ValueError("bad shape: " + text)
            if any(c not in "0123456789" for c in hour + minute):
                raise ValueError("bad digit: " + text)
            @ZERO@
            h, m = int(hour), int(minute)
            if m > 59:
                raise ValueError("bad minute: " + text)
            if suffix == "":
                @PLAIN@
            if h < @LO@ or h > @HI@:
                raise ValueError("bad hour: " + text)
            @WRAP@
            if suffix == "pm":
                h += 12
            return h * 60 + m
        """

    def _build(self, p, **edit):
        suffix = (
            "pass" if p["forms"] == "24" else 'if text[-2:] in ("am", "pm"):\n    body, suffix = text[:-2], text[-2:]'
        )
        plain = (
            'raise ValueError("no am or pm: " + text)'
            if p["forms"] == "12"
            else 'if h > 23:\n    raise ValueError("bad hour: " + text)\nreturn h * 60 + m'
        )
        zero = {
            "required": 'if len(hour) != 2:\n    raise ValueError("hour needs two digits: " + text)',
            "forbidden": 'if len(hour) == 2 and hour[0] == "0":\n    raise ValueError("leading zero: " + text)',
            "optional": "pass",
        }[p["zero"]]
        lo, hi = ("1", "12") if p["noon"] == "1-12" else ("0", "11")
        parts = {
            "SUFFIX": suffix,
            "MINUTE_LEN": "len(minute) != 2",
            "ZERO": zero,
            "PLAIN": plain,
            "LO": lo,
            "HI": hi,
            "WRAP": "h = h % 12",
        }
        return src(self._TEMPLATE, **{**parts, **edit})

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        hour = {"required": "[0-9][0-9]", "forbidden": "[1-9]?[0-9]", "optional": "[0-9][0-9]?"}[p["zero"]]
        suffix = {"24": "", "12": "am|pm", "both": "am|pm|"}[p["forms"]]
        if p["noon"] == "1-12":
            twelve = (
                "if not 1 <= hour <= 12:\n    raise ValueError(text)\nbase = 0 if hour == 12 else hour\n"
                'return (base + (12 if suffix == "pm" else 0)) * 60 + minute'
            )
        else:
            twelve = (
                "if hour > 11:\n    raise ValueError(text)\n"
                'return (hour + (0 if suffix == "am" else 12)) * 60 + minute'
            )
        return [
            src(
                """
            import re

            def parse_clock(text):
                m = re.fullmatch(@PATTERN@, text)
                if m is None:
                    raise ValueError(text)
                hour, minute, suffix = int(m.group(1)), int(m.group(2)), m.group(3)
                if suffix == "":
                    if hour > 23:
                        raise ValueError(text)
                    return hour * 60 + minute
                @TWELVE@
            """,
                PATTERN=repr(f"({hour}):([0-5][0-9])({suffix})"),
                TWELVE=twelve,
            )
        ]

    def misreadings(self, p):
        other = {"required": "optional", "forbidden": "optional", "optional": "required"}[p["zero"]]
        out = [
            ("zero-rule", self.reference(dict(p, zero=other))),
            ("one-digit-minutes", self._build(p, MINUTE_LEN="len(minute) < 1 or len(minute) > 2")),
        ]
        if p["forms"] != "12":
            out.append(("accepts-24", self.reference(p).replace("if h > 23:", "if h > 24:")))
        if p["forms"] == "24":
            out.append(("accepts-am-pm", self.reference(dict(p, forms="both"))))
            return out
        if p["forms"] == "12":
            out.append(("accepts-24-hour-form", self.reference(dict(p, forms="both"))))
        if p["noon"] == "1-12":
            out += [("no-wrap-at-12", self._build(p, WRAP="pass")), ("accepts-hour-0", self._build(p, LO="0"))]
        else:
            out.append(("accepts-hour-12", self._build(p, HI="12")))
        out.append(
            (
                "uppercase-suffix",
                self._build(
                    p,
                    SUFFIX=('if text[-2:].lower() in ("am", "pm"):\n    body, suffix = text[:-2], text[-2:].lower()'),
                ),
            )
        )
        return out

    def inputs(self, rng, p, n):
        fixed = [
            "0:00",
            "00:00",
            "7:05",
            "07:05",
            "19:05",
            "23:59",
            "24:00",
            "12:00",
            "12:30",
            "0:30",
            "7:5",
            "7:005",
            "007:05",
            "7:60",
            "7:59",
            "",
            ":",
            "7:05am",
            "7:05pm",
            "07:05pm",
            "12:30am",
            "12:30pm",
            "0:30am",
            "0:30pm",
            "00:30am",
            "00:30pm",
            "11:00pm",
            "11:59pm",
            "1:00pm",
            "01:00pm",
            "13:00pm",
            "12:00am",
            "7:05PM",
            "7:05AM",
            "7:05 pm",
            " 7:05",
            "7.05",
            "705",
            "7:05p",
            "am",
            "1:00amam",
            "11:59am",
            "10:00",
            "10:00pm",
            "0:00pm",
            "12:00pm",
            "09:30",
            "9:30",
            "23:5",
        ]
        out = [[s] for s in fixed]
        while len(out) < n:
            h = rng.choice([0, 0, 1, 7, 9, 10, 11, 12, 12, 13, 19, 23, 24])
            hour = f"{h:02d}" if rng.random() < 0.5 else str(h)
            minute = rng.choice(["00", "05", "30", "59", "60", "7"])
            suffix = rng.choice(["", "", "am", "pm", "pm", "AM", " pm"])
            out.append([hour + ":" + minute + suffix])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0], 12)
