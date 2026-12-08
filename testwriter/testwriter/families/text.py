"""Families over strings and small records: slugs, run-length encoding, checksums, versions, word counts, pages."""

from __future__ import annotations

import string

from ..core import Family, arity, is_int, is_str, src

LETTERS = string.ascii_letters


class Slugify(Family):
    name = "slugify"
    entry = "slugify"
    aliases = {"slugify": ["make_slug", "to_slug", "url_slug"]}

    def sample_params(self, rng):
        return {"sep": rng.choice(["-", "_"]), "max_len": rng.choice([0, 0, 8, 12, 20])}

    def signature(self, p):
        return "def slugify(text: str) -> str"

    def doc(self, p):
        cut = (
            f" Then, if the result is longer than {p['max_len']} characters, keep only its first {p['max_len']} "
            f"characters and remove any '{p['sep']}' left at the end."
            if p["max_len"]
            else ""
        )
        return (
            "Make a URL slug: lowercase `text`, replace every run of one or more characters that are not ASCII "
            f"letters or digits with a single '{p['sep']}', and remove '{p['sep']}' from both ends.{cut} "
            "Return '' if nothing is left."
        )

    def _cut(self, p, var="slug"):
        if not p["max_len"]:
            return "pass"
        return f"{var} = {var}[:{p['max_len']}].rstrip({p['sep']!r})"

    def reference(self, p):
        return src(
            """
            import re

            def slugify(text):
                slug = re.sub(r"[^a-z0-9]+", @SEP@, text.lower()).strip(@SEP@)
                @CUT@
                return slug
            """,
            SEP=repr(p["sep"]),
            CUT=self._cut(p),
        )

    def variants(self, p):
        return [
            src(
                """
            def slugify(text):
                parts, word = [], ""
                for ch in text:
                    c = ch.lower()
                    if ("a" <= c <= "z") or ("0" <= c <= "9"):
                        word += c
                    elif word:
                        parts.append(word)
                        word = ""
                if word:
                    parts.append(word)
                out = @SEP@.join(parts)
                @CUT@
                return out
            """,
                SEP=repr(p["sep"]),
                CUT=self._cut(p, "out"),
            )
        ]

    def misreadings(self, p):
        sep = repr(p["sep"])
        cut = self._cut(p)
        out = [
            (
                "no-collapse",
                src(
                    """
                import re

                def slugify(text):
                    slug = re.sub(r"[^a-z0-9]", @SEP@, text.lower()).strip(@SEP@)
                    @CUT@
                    return slug
                """,
                    SEP=sep,
                    CUT=cut,
                ),
            ),
            (
                "keeps-case",
                src(
                    """
                import re

                def slugify(text):
                    slug = re.sub(r"[^a-zA-Z0-9]+", @SEP@, text).strip(@SEP@)
                    @CUT@
                    return slug
                """,
                    SEP=sep,
                    CUT=cut,
                ),
            ),
            (
                "strip-left-only",
                src(
                    """
                import re

                def slugify(text):
                    slug = re.sub(r"[^a-z0-9]+", @SEP@, text.lower()).lstrip(@SEP@)
                    @CUT@
                    return slug
                """,
                    SEP=sep,
                    CUT=cut,
                ),
            ),
        ]
        if p["max_len"]:
            n = p["max_len"]
            out.append(
                (
                    "cut-keeps-separator",
                    src(
                        """
                import re

                def slugify(text):
                    slug = re.sub(r"[^a-z0-9]+", @SEP@, text.lower()).strip(@SEP@)
                    return slug[:@N@]
                """,
                        SEP=sep,
                        N=str(n),
                    ),
                )
            )
            out.append(
                (
                    "cut-before-clean",
                    src(
                        """
                import re

                def slugify(text):
                    return re.sub(r"[^a-z0-9]+", @SEP@, text[:@N@].lower()).strip(@SEP@)
                """,
                        SEP=sep,
                        N=str(n),
                    ),
                )
            )
        return out

    def inputs(self, rng, p, n):
        out = [
            [""],
            ["---"],
            ["Hello World"],
            ["  Hello,  World!  "],
            ["a"],
            ["A-B_C"],
            ["x" * 25],
            ["Café au lait"[:3] + "e au lait"],
            ["2024 Report: Q3/Q4"],
            ["__init__"],
            ["a  -  b"],
            ["The quick brown fox jumps"],
            ["one two three four five six"],
        ]
        alphabet = "abcXYZ019 -_!.,"
        while len(out) < n:
            out.append(["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 28)))])
        return [x for x in out if self.valid(p, x)]

    def domain(self, p):
        return "`text` is a string of at most 80 printable ASCII characters (codes 32 to 126)."

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0])


class RunLength(Family):
    name = "run_length"
    entry = "rle"
    aliases = {"rle": ["run_length_encode", "encode_runs", "compress_runs"]}

    def sample_params(self, rng):
        return {"count_first": rng.random() < 0.5, "omit_one": rng.random() < 0.5}

    def signature(self, p):
        return "def rle(text: str) -> str"

    def doc(self, p):
        order = (
            "the run length followed by the character"
            if p["count_first"]
            else "the character followed by the run length"
        )
        one = " A run of length 1 is written as the character alone, with no number." if p["omit_one"] else ""
        return (
            "Run-length encode `text`: each maximal run of the same character (case-sensitive) becomes "
            f"{order}, written in decimal.{one} The empty string encodes to ''."
        )

    def _piece(self, p, ch="ch", n="n"):
        body = f"str({n}) + {ch}" if p["count_first"] else f"{ch} + str({n})"
        if p["omit_one"]:
            return f"({ch} if {n} == 1 else {body})"
        return f"({body})"

    def reference(self, p):
        return src(
            """
            from itertools import groupby

            def rle(text):
                out = []
                for ch, run in groupby(text):
                    n = len(list(run))
                    out.append(@PIECE@)
                return "".join(out)
            """,
            PIECE=self._piece(p),
        )

    def variants(self, p):
        return [
            src(
                """
            def rle(text):
                if not text:
                    return ""
                out = ""
                prev, n = text[0], 1
                for ch in text[1:]:
                    if ch == prev:
                        n += 1
                    else:
                        out += @PIECE@
                        prev, n = ch, 1
                out += @PIECE@
                return out
            """,
                PIECE=self._piece(p, "prev", "n"),
            )
        ]

    def misreadings(self, p):
        return [
            ("order", self.reference(dict(p, count_first=not p["count_first"]))),
            ("ones-rule", self.reference(dict(p, omit_one=not p["omit_one"]))),
            (
                "case-insensitive",
                src(
                    """
                from itertools import groupby

                def rle(text):
                    out = []
                    for ch, run in groupby(text, key=str.lower):
                        run = list(run)
                        ch, n = run[0], len(run)
                        out.append(@PIECE@)
                    return "".join(out)
                """,
                    PIECE=self._piece(p),
                ),
            ),
            (
                "single-digit-count",
                src(
                    """
                from itertools import groupby

                def rle(text):
                    out = []
                    for ch, run in groupby(text):
                        n = len(list(run)) % 10
                        out.append(@PIECE@)
                    return "".join(out)
                """,
                    PIECE=self._piece(p),
                ),
            ),
        ]

    def inputs(self, rng, p, n):
        out = [[""], ["a"], ["aa"], ["ab"], ["aAa"], ["aaaaaaaaaaaa"], ["aabccc"], ["  "], ["1112"], ["abcabc"]]
        while len(out) < n:
            text = "".join(rng.choice("aaabBc1 ") * rng.choice([1, 1, 2, 3, 11]) for _ in range(rng.randint(0, 5)))
            out.append([text[:80]])
        return out

    def domain(self, p):
        return "`text` is a string of at most 80 printable ASCII characters (codes 32 to 126)."

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0])


class Luhn(Family):
    name = "luhn"
    entry = "luhn_ok"
    aliases = {"luhn_ok": ["is_luhn_valid", "check_luhn", "luhn_valid"]}

    def sample_params(self, rng):
        return {"seps": rng.choice(["", " ", " -"]), "min_len": rng.choice([2, 2, 8, 13])}

    def signature(self, p):
        return "def luhn_ok(number: str) -> bool"

    def doc(self, p):
        seps = {
            "": "No other characters are allowed.",
            " ": "Spaces may appear anywhere and are ignored; no other characters are allowed.",
            " -": "Spaces and hyphens may appear anywhere and are ignored; no other characters are allowed.",
        }
        return (
            "Return True if `number` is valid under the Luhn checksum: starting from the rightmost digit, double "
            "every second digit (the second from the right, the fourth, and so on), subtract 9 from any doubled "
            "value above 9, and add up all the digits; the number is valid if the total is a multiple of 10. "
            f"{seps[p['seps']]} After removing ignored characters there must be at least {p['min_len']} digits; "
            "otherwise, or if any other character appears, return False."
        )

    def reference(self, p):
        return src(
            """
            def luhn_ok(number):
                digits = "".join(ch for ch in number if ch not in @SEPS@)
                if len(digits) < @MIN@ or any(ch not in "0123456789" for ch in digits):
                    return False
                total = 0
                for i, ch in enumerate(reversed(digits)):
                    d = int(ch)
                    if i % 2 == 1:
                        d *= 2
                        if d > 9:
                            d -= 9
                    total += d
                return total % 10 == 0
            """,
            SEPS=repr(p["seps"]) if p["seps"] else '""',
            MIN=str(p["min_len"]),
        )

    def variants(self, p):
        return [
            src(
                """
            def luhn_ok(number):
                cleaned = [c for c in number if c not in @SEPS@]
                if not all(c.isascii() and c.isdigit() for c in cleaned) or len(cleaned) < @MIN@:
                    return False
                table = [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]
                total = sum(int(c) if k % 2 == 0 else table[int(c)] for k, c in enumerate(cleaned[::-1]))
                return total % 10 == 0
            """,
                SEPS=repr(p["seps"]) if p["seps"] else '""',
                MIN=str(p["min_len"]),
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        return [
            ("doubles-from-left", ref.replace("enumerate(reversed(digits))", "enumerate(digits)")),
            ("doubles-rightmost", ref.replace("if i % 2 == 1:", "if i % 2 == 0:")),
            (
                "no-subtract-nine",
                ref.replace("if d > 9:\n                d -= 9", "if d > 9:\n                d -= 10"),
            ),
            (
                "length-off-by-one",
                ref.replace("len(digits) < " + str(p["min_len"]), "len(digits) <= " + str(p["min_len"])),
            ),
        ] + (
            []
            if p["seps"] == " -"
            else [
                (
                    "ignores-any-separator",
                    ref.replace("ch not in " + (repr(p["seps"]) if p["seps"] else '""'), 'ch not in " -"'),
                ),
            ]
        )

    def inputs(self, rng, p, n):
        out = [
            [""],
            ["0"],
            ["00"],
            ["18"],
            ["59"],
            ["4539 3195 0343 6467"],
            ["4539-3195-0343-6467"],
            ["4539319503436467"],
            ["4539319503436466"],
            ["79927398713"],
            ["7992739871x"],
            [" 0 0 "],
            ["1-8"],
        ]
        while len(out) < n:
            k = rng.randint(0, 18)
            body = "".join(rng.choice("0123456789") for _ in range(k))
            if rng.random() < 0.3:
                body = " ".join(body[i : i + 4] for i in range(0, len(body), 4))
            if rng.random() < 0.15:
                body = body.replace(" ", "-")
            if rng.random() < 0.05:
                body += "a"
            out.append([body])
        return out

    def domain(self, p):
        return "`number` is a string of at most 40 printable ASCII characters (codes 32 to 126)."

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0], max_len=40)


class CompareVersions(Family):
    name = "compare_versions"
    entry = "compare_versions"
    aliases = {"compare_versions": ["version_cmp", "cmp_versions", "compare_release"]}

    def sample_params(self, rng):
        return {"pad": rng.random() < 0.5}

    def signature(self, p):
        return "def compare_versions(a: str, b: str) -> int"

    def doc(self, p):
        rule = (
            "Missing components count as 0, so '1.0' equals '1'."
            if p["pad"]
            else "If one version's components are a prefix of the other's, the longer version is greater, so "
            "'1.0' is greater than '1'."
        )
        return (
            "Versions are non-empty strings of dot-separated components, each made only of the digits 0-9, such "
            "as '1.10.0'. Compare a and b component by component, from the left, as integers (so '1.10' is "
            f"greater than '1.9' and '1.01' equals '1.1'). {rule} Return -1 if a < b, 0 if they are equal and 1 "
            "if a > b. Raise ValueError if either version is not of that form."
        )

    def reference(self, p):
        pad = "n = max(len(x), len(y))\nx += [0] * (n - len(x))\ny += [0] * (n - len(y))" if p["pad"] else "pass"
        return src(
            """
            def compare_versions(a, b):
                def parse(v):
                    parts = v.split(".")
                    if any(not part or any(c not in "0123456789" for c in part) for part in parts):
                        raise ValueError("bad version: " + v)
                    return [int(part) for part in parts]

                x, y = parse(a), parse(b)
                @PAD@
                return (x > y) - (x < y)
            """,
            PAD=pad,
        )

    def variants(self, p):
        tail = "return 0" if p["pad"] else "return (len(xs) > len(ys)) - (len(xs) < len(ys))"
        return [
            src(
                """
            import re

            def compare_versions(a, b):
                for v in (a, b):
                    if not re.fullmatch(r"[0-9]+(\\.[0-9]+)*", v):
                        raise ValueError(v)
                xs = [int(t) for t in a.split(".")]
                ys = [int(t) for t in b.split(".")]
                for i in range(max(len(xs), len(ys))):
                    if @PAD@:
                        u = xs[i] if i < len(xs) else 0
                        w = ys[i] if i < len(ys) else 0
                    else:
                        if i >= len(xs) or i >= len(ys):
                            break
                        u, w = xs[i], ys[i]
                    if u != w:
                        return 1 if u > w else -1
                @TAIL@
            """,
                PAD="True" if p["pad"] else "False",
                TAIL=tail,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        return [
            ("prefix-rule", self.reference(dict(p, pad=not p["pad"]))),
            (
                "string-components",
                ref.replace("return [int(part) for part in parts]", "return parts")
                .replace("[0] * (n - len(x))", "['0'] * (n - len(x))")
                .replace("[0] * (n - len(y))", "['0'] * (n - len(y))"),
            ),
            (
                "no-validation",
                ref.replace(
                    'if any(not part or any(c not in "0123456789" for c in part) for part in parts):', "if not v:"
                ),
            ),
            ("inverted", ref.replace("return (x > y) - (x < y)", "return (x < y) - (x > y)")),
        ]

    def inputs(self, rng, p, n):
        out = [
            ["1", "1"],
            ["1.0", "1"],
            ["1", "1.0"],
            ["1.10", "1.9"],
            ["1.01", "1.1"],
            ["0.0.1", "0.0.01"],
            ["2", "10"],
            ["1..2", "1"],
            ["", "1"],
            ["1.a", "1"],
            ["1.2", "1.2.0.0"],
            [".1", "1"],
            ["1.", "1"],
            ["10.0", "9.99"],
            ["01", "1"],
        ]
        while len(out) < n:

            def ver():
                k = rng.randint(1, 4)
                return ".".join(str(rng.choice([0, 0, 1, 2, 9, 10, 11])) for _ in range(k))

            a, b = ver(), ver()
            if rng.random() < 0.3:
                b = a + rng.choice([".0", ".0.0", ".1", ""])
            out.append([a, b] if rng.random() < 0.5 else [b, a])
        return out

    def domain(self, p):
        return "`a` and `b` are strings of at most 30 printable ASCII characters (codes 32 to 126)."

    def valid(self, p, args):
        return arity(args, 2) and is_str(args[0], 30) and is_str(args[1], 30)


class TopWords(Family):
    name = "top_words"
    entry = "top_words"
    aliases = {"top_words": ["most_common_words", "frequent_words", "top_k_words"]}

    def sample_params(self, rng):
        return {"tie": rng.choice(["alpha", "first"]), "fold": rng.random() < 0.5}

    def signature(self, p):
        return "def top_words(words: list[str], k: int) -> list[str]"

    def doc(self, p):
        fold = (
            " Words that differ only in letter case are the same word and are reported in lowercase."
            if p["fold"]
            else " Words are case-sensitive: 'Go' and 'go' are different words."
        )
        tie = (
            "alphabetically (by plain string comparison)"
            if p["tie"] == "alpha"
            else "by where the word first appears in `words`, earliest first"
        )
        return (
            f"Return the k most frequent words in `words`, most frequent first.{fold} Words with the same count "
            f"are ordered {tie}. If there are fewer than k distinct words, return all of them. k = 0 gives []. "
            "Raise ValueError if k < 0."
        )

    def reference(self, p):
        norm = "[w.lower() for w in words]" if p["fold"] else "list(words)"
        key = "(-counts[w], w)" if p["tie"] == "alpha" else "(-counts[w], first[w])"
        return src(
            """
            from collections import Counter

            def top_words(words, k):
                if k < 0:
                    raise ValueError("k must not be negative")
                ws = @NORM@
                counts = Counter(ws)
                first = {}
                for i, w in enumerate(ws):
                    first.setdefault(w, i)
                return sorted(counts, key=lambda w: @KEY@)[:k]
            """,
            NORM=norm,
            KEY=key,
        )

    def variants(self, p):
        norm = "w.lower()" if p["fold"] else "w"
        order = (
            "ranked.sort(key=lambda item: item[1])\nranked.sort(key=lambda item: -item[0])"
            if p["tie"] == "alpha"
            else "ranked.sort(key=lambda item: -item[0])"
        )
        return [
            src(
                """
            def top_words(words, k):
                if not k >= 0:
                    raise ValueError("negative k")
                counts = {}
                for w in words:
                    key = @NORM@
                    counts[key] = counts.get(key, 0) + 1
                ranked = [(c, w) for w, c in counts.items()]
                @ORDER@
                return [w for _, w in ranked][:k]
            """,
                NORM=norm,
                ORDER=order,
            )
        ]

    def misreadings(self, p):
        return [
            ("tie-rule", self.reference(dict(p, tie="first" if p["tie"] == "alpha" else "alpha"))),
            ("case-rule", self.reference(dict(p, fold=not p["fold"]))),
            ("least-frequent-first", self.reference(p).replace("(-counts[w],", "(counts[w],")),
            ("negative-k-empty", self.reference(p).replace('raise ValueError("k must not be negative")', "return []")),
        ]

    def inputs(self, rng, p, n):
        out = [
            [[], 2],
            [["a"], 0],
            [["a"], -1],
            [["b", "a"], 2],
            [["b", "a", "b"], 1],
            [["Go", "go", "GO", "b", "b"], 2],
            [["x", "y", "z"], 5],
            [["pear", "apple", "pear", "apple", "fig"], 2],
            [["B", "a", "b", "A"], 3],
        ]
        vocab = ["a", "b", "A", "B", "go", "Go", "fig", "pear", "Pear", "zoo"]
        while len(out) < n:
            words = [rng.choice(vocab) for _ in range(rng.randint(0, 9))]
            out.append([words, rng.randint(-1, 5)])
        return out

    def domain(self, p):
        return "`words` is a list of at most 40 words, each a non-empty string of at most 12 ASCII letters (a-z, A-Z), and `k` is an integer from -100 to 100."

    def valid(self, p, args):
        return (
            arity(args, 2)
            and isinstance(args[0], list)
            and len(args[0]) <= 40
            and all(is_str(w, 12, LETTERS) and w for w in args[0])
            and is_int(args[1], -100, 100)
        )


class PageBounds(Family):
    name = "page_bounds"
    entry = "page_bounds"
    aliases = {"page_bounds": ["page_range", "page_slice", "page_window"]}

    def sample_params(self, rng):
        return {"base": rng.choice([0, 1]), "outside": rng.choice(["empty", "raise"])}

    def signature(self, p):
        return "def page_bounds(total: int, per_page: int, page: int) -> list[int]"

    def doc(self, p):
        outside = (
            "For a page that does not exist, return [total, total]."
            if p["outside"] == "empty"
            else "For a page that does not exist, raise IndexError."
        )
        return (
            f"Items are numbered 0 to total - 1 and shown per_page at a time, on pages numbered from {p['base']}. "
            "Return [first, end]: the index of the first item on `page` and one past the index of its last "
            "item. The last page may hold fewer than per_page items. When total is 0 there are no pages. "
            f"{outside} Raise ValueError if total < 0 or per_page < 1 (this check comes first)."
        )

    def reference(self, p):
        miss = "return [total, total]" if p["outside"] == "empty" else 'raise IndexError("no such page")'
        return src(
            """
            def page_bounds(total, per_page, page):
                if total < 0 or per_page < 1:
                    raise ValueError("bad sizes")
                pages = (total + per_page - 1) // per_page
                i = page - @BASE@
                if i < 0 or i >= pages:
                    @MISS@
                start = i * per_page
                return [start, min(start + per_page, total)]
            """,
            BASE=str(p["base"]),
            MISS=miss,
        )

    def variants(self, p):
        miss = "return [total, total]" if p["outside"] == "empty" else "raise IndexError(page)"
        return [
            src(
                """
            import math

            def page_bounds(total, per_page, page):
                if per_page < 1 or total < 0:
                    raise ValueError("bad sizes")
                index = page - @BASE@
                if not 0 <= index < math.ceil(total / per_page):
                    @MISS@
                first = per_page * index
                end = first + per_page
                if end > total:
                    end = total
                return [first, end]
            """,
                BASE=str(p["base"]),
                MISS=miss,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        return [
            ("base", self.reference(dict(p, base=1 - p["base"]))),
            ("outside-rule", self.reference(dict(p, outside="raise" if p["outside"] == "empty" else "empty"))),
            ("floor-pages", ref.replace("(total + per_page - 1) // per_page", "total // per_page")),
            ("no-clamp", ref.replace("min(start + per_page, total)", "start + per_page")),
            (
                "checks-page-first",
                src(
                    """
                def page_bounds(total, per_page, page):
                    if per_page < 1:
                        raise ValueError("bad sizes")
                    pages = (max(total, 0) + per_page - 1) // per_page
                    i = page - @BASE@
                    if i < 0 or i >= pages:
                        @MISS@
                    if total < 0:
                        raise ValueError("bad sizes")
                    start = i * per_page
                    return [start, min(start + per_page, total)]
                """,
                    BASE=str(p["base"]),
                    MISS="return [total, total]" if p["outside"] == "empty" else 'raise IndexError("no such page")',
                ),
            ),
        ]

    def inputs(self, rng, p, n):
        out = []
        for total, per in [(0, 5), (1, 1), (10, 3), (10, 5), (9, 3), (7, 10), (-1, 3), (5, 0), (5, -2)]:
            for page in [-1, 0, 1, 2, 3, 4]:
                out.append([total, per, page])
        while len(out) < n:
            out.append([rng.randint(-1, 30), rng.randint(-1, 8), rng.randint(-1, 8)])
        return out

    def domain(self, p):
        return "`total`, `per_page` and `page` are integers from -1000000 to 1000000."

    def valid(self, p, args):
        return arity(args, 3) and all(is_int(a, -(10**6), 10**6) for a in args)
