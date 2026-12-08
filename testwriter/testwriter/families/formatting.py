"""Families over text formatting: word wrap, truncation, identifier case, titles, digit masks, templates, word
lists and column layout."""

from __future__ import annotations

import string

from ..core import Family, arity, is_int, is_str, src

PRINTABLE = "".join(chr(c) for c in range(32, 127))
LETTERS = string.ascii_letters
DIGITS = string.digits


class WrapText(Family):
    name = "wrap_text"
    entry = "wrap_text"
    aliases = {"wrap_text": ["word_wrap", "wrap_lines", "fold_text", "break_lines"]}

    def sample_params(self, rng):
        return {"long": rng.choice(["break", "overflow"]), "newline": rng.choice(["hard", "space"])}

    def signature(self, p):
        return "def wrap_text(text: str, width: int) -> list[str]"

    def doc(self, p):
        nl = (
            "Each newline ends a paragraph: wrap the paragraphs separately and concatenate their lines in order "
            "(a paragraph with no words adds no lines)."
            if p["newline"] == "hard"
            else "A newline is treated exactly like a space."
        )
        long = (
            "A word longer than `width` always begins a new line (ending the current line, if it has words) and "
            "is cut into pieces of `width` characters, the last piece possibly shorter; every piece but the last "
            "is a line of its own, and the last piece becomes the current line, so following words may join it."
            if p["long"] == "break"
            else "A word longer than `width` is never cut: it gets a line of its own (ending the current line, if it "
            "has words), longer than `width`, and the next word starts a new line."
        )
        return (
            "Wrap `text` into lines and return them as a list of strings. `text` holds printable ASCII "
            "characters and newlines ('\\n'); a word is a maximal run of characters that are neither spaces nor "
            f"newlines. {nl} Fill lines greedily, keeping the words in order; a line is its words joined by "
            "single spaces, with no leading or trailing spaces. The first word starts the first line; each later "
            "word joins the current line if that line, with one space and the word added, is at most `width` "
            f"characters long, and otherwise starts a new line. {long} Text with no words gives []. Raise "
            "ValueError if `width` < 1."
        )

    def _build(self, p, cmp="<=", fill=False, alone=False, blank=False, single=False):
        if p["long"] == "break":
            tail = 'lines.extend(pieces)\nline = ""' if alone else "lines.extend(pieces[:-1])\nline = pieces[-1]"
            long = "pieces = [word[i:i + width] for i in range(0, len(word), width)]\n" + tail
        else:
            long = 'lines.append(word)\nline = ""'
        fill_code = (
            (
                "if line and len(word) > width and len(line) + 1 < width:\n"
                "    room = width - len(line) - 1\n"
                '    lines.append(line + " " + word[:room])\n'
                "    word = word[room:]\n"
                '    line = ""'
            )
            if fill
            else ""
        )
        return src(
            """
            def wrap_text(text, width):
                if width < 1:
                    raise ValueError("width must be at least 1")
                lines = []
                for para in @PARAS@:
                    line = ""
                    for word in @WORDS@:
                        if line and len(line) + 1 + len(word) @CMP@ width:
                            line += " " + word
                            continue
                        @FILL@
                        if line:
                            lines.append(line)
                        line = word
                        if len(word) > width:
                            @LONG@
                    if @END@:
                        lines.append(line)
                return lines
            """,
            PARAS='text.split("\\n")' if p["newline"] == "hard" else "[text]",
            WORDS='para.replace("\\n", " ").split(" ")' if single else "para.split()",
            CMP=cmp,
            FILL=fill_code,
            LONG=long,
            END="line or not para.split()" if blank else "line",
        )

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        return [
            src(
                """
            def wrap_text(text, width):
                if not width >= 1:
                    raise ValueError("bad width")
                tokens = []
                for chunk in @PARAS@:
                    for w in chunk.split(" "):
                        if not w:
                            continue
                        if len(w) <= width:
                            tokens.append((w, False, False))
                        elif @BREAK@:
                            parts = [w[k:k + width] for k in range(0, len(w), width)]
                            for j, part in enumerate(parts):
                                tokens.append((part, j == 0, j < len(parts) - 1))
                        else:
                            tokens.append((w, True, True))
                    tokens.append(None)
                out, cur, used = [], [], 0
                for tok in tokens:
                    if tok is None:
                        if cur:
                            out.append(" ".join(cur))
                        cur, used = [], 0
                        continue
                    piece, starts, ends = tok
                    if cur and (starts or used + 1 + len(piece) > width):
                        out.append(" ".join(cur))
                        cur, used = [], 0
                    used = used + 1 + len(piece) if cur else len(piece)
                    cur.append(piece)
                    if ends:
                        out.append(" ".join(cur))
                        cur, used = [], 0
                return out
            """,
                PARAS='text.split("\\n")' if p["newline"] == "hard" else '[text.replace("\\n", " ")]',
                BREAK="True" if p["long"] == "break" else "False",
            )
        ]

    def misreadings(self, p):
        out = [
            ("strict-width", self._build(p, cmp="<")),
            ("long-word-rule", self._build(dict(p, long="overflow" if p["long"] == "break" else "break"))),
            ("newline-rule", self._build(dict(p, newline="space" if p["newline"] == "hard" else "hard"))),
        ]
        if p["long"] == "break":
            out.append(("fills-line-before-cutting", self._build(p, fill=True)))
        if p["newline"] == "hard":
            out.append(("blank-paragraph-line", self._build(p, blank=True)))
        if p["long"] == "break":
            out.append(("last-piece-alone", self._build(p, alone=True)))
        out.append(("splits-on-single-spaces", self._build(p, single=True)))
        return out[:6]

    def inputs(self, rng, p, n):
        out = [
            ["", 5],
            ["   ", 3],
            ["\n\n", 3],
            ["a", 1],
            ["abc", 3],
            ["abcd", 3],
            ["ab cd", 5],
            ["ab cd", 4],
            ["ab  cd ef", 5],
            ["  hello   world  ", 5],
            ["hello world", 11],
            ["hello world", 10],
            ["one two three four", 9],
            ["the quick brown fox jumps over", 10],
            ["a bb ccc dddd", 4],
            ["ab abcdefgh c", 3],
            ["xy abcdefg", 4],
            ["abcdefghij", 4],
            ["abcdefgh ij", 4],
            ["ab abcdefg z", 5],
            ["a\nb", 10],
            ["a b\nc d", 3],
            ["a\n\nb c", 3],
            ["one\ntwo three", 9],
            ["\nab cd\n", 5],
            ["abc defghij k", 6],
            ["to be or not", 5],
            ["x", 0],
            ["x", -1],
            ["", 0],
        ]
        vocab = ["a", "to", "be", "the", "word", "quick", "brown", "abcdefg", "wrapping", "x", "it's", "q-r"]
        while len(out) < n:
            parts = []
            for _ in range(rng.randint(0, 7)):
                parts.append(rng.choice(vocab))
                parts.append(rng.choice([" ", " ", " ", "  ", "\n", " \n"]))
            text = "".join(parts)
            if rng.random() < 0.5:
                text = text.strip(" \n")
            out.append([text[:80], rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 10, 12])])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_str(args[0], alphabet=PRINTABLE + "\n") and is_int(args[1])


class Truncate(Family):
    name = "truncate"
    entry = "truncate"
    aliases = {"truncate": ["shorten", "clip_text", "abbreviate", "cut_text"]}

    def sample_params(self, rng):
        count = rng.random() < 0.5
        return {
            "ell": rng.choice(["...", "...", ".."]),
            "count": count,
            "cut": rng.choice(["word", "any"]),
            "tiny": rng.choice(["ellipsis", "text", "raise"]) if count else "",
        }

    def signature(self, p):
        return "def truncate(text: str, limit: int) -> str"

    def doc(self, p):
        e, n = p["ell"], len(p["ell"])
        tiny = {
            "": "",
            "ellipsis": f" Otherwise, if `limit` < {n}, return the first `limit` characters of '{e}'.",
            "text": f" Otherwise, if `limit` < {n}, return the first `limit` characters of `text`, with no ellipsis.",
            "raise": f" Otherwise, if `limit` < {n}, raise ValueError.",
        }[p["tiny"]]
        room = (
            f"The result, ellipsis included, must be at most `limit` characters long, so at most `limit` - {n} "
            "characters of `text` are kept; call that number the room."
            if p["count"]
            else "The ellipsis does not count toward `limit`: at most `limit` characters of `text` are kept (call "
            "that number the room), so the result can be longer than `limit`."
        )
        cut = (
            "Keep the first k words of `text` joined by single spaces, for the largest k whose joined length is "
            "at most the room; if the first word alone is longer than the room, keep the first room characters "
            "of `text` instead."
            if p["cut"] == "word"
            else "Keep exactly the first room characters of `text`, even if that splits a word or ends with a space."
        )
        return (
            "`text` is printable ASCII made of words separated by single spaces, with no space at either end; "
            "it may be empty. Raise ValueError if `limit` < 0 (this check comes first). If `text` has at most "
            f"`limit` characters, return it unchanged.{tiny} Otherwise shorten it and append the ellipsis "
            f"'{e}'. {room} {cut}"
        )

    def _build(self, p, fits="<=", fallback=True, strip=False, check=True):
        tiny = {
            "ellipsis": f"return {p['ell']!r}[:limit]",
            "text": "return text[:limit]",
            "raise": 'raise ValueError("limit is shorter than the ellipsis")',
        }
        room = f"room = limit - {len(p['ell'])}\nif room < 0:\n    {tiny[p['tiny']]}" if p["count"] else "room = limit"
        if p["cut"] == "word":
            keep = (
                'kept = ""\n'
                'for word in text.split(" "):\n'
                '    joined = kept + " " + word if kept else word\n'
                "    if len(joined) > room:\n"
                "        break\n"
                "    kept = joined"
            )
            if fallback:
                keep += "\nif not kept:\n    kept = text[:room]"
        else:
            keep = 'kept = text[:room].rstrip(" ")' if strip else "kept = text[:room]"
        guard = 'if limit < 0:\n    raise ValueError("limit must not be negative")' if check else ""
        return src(
            """
            def truncate(text, limit):
                @GUARD@
                if len(text) @FITS@ limit:
                    return text
                @ROOM@
                @KEEP@
                return kept + @ELL@
            """,
            GUARD=guard,
            FITS=fits,
            ROOM=room,
            KEEP=keep,
            ELL=repr(p["ell"]),
        )

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        tiny = {
            "ellipsis": "return ell[:limit]",
            "text": "return text[:limit]",
            "raise": 'raise ValueError("too short")',
            "": "pass",
        }[p["tiny"]]
        return [
            src(
                """
            def truncate(text, limit):
                if not limit >= 0:
                    raise ValueError("negative limit")
                if limit >= len(text):
                    return text
                ell = @ELL@
                room = limit - len(ell) if @COUNT@ else limit
                if room < 0:
                    @TINY@
                if @WORD@:
                    cut = text.rfind(" ", 0, room + 1)
                    head = text[:cut] if cut > 0 else text[:room]
                else:
                    head = "".join(ch for i, ch in enumerate(text) if i < room)
                return head + ell
            """,
                ELL=repr(p["ell"]),
                COUNT=str(p["count"]),
                TINY=tiny,
                WORD=str(p["cut"] == "word"),
            )
        ]

    def misreadings(self, p):
        flip_count = dict(p, count=not p["count"], tiny="" if p["count"] else "ellipsis")
        out = [
            ("ellipsis-count-rule", self._build(flip_count)),
            ("cut-rule", self._build(dict(p, cut="any" if p["cut"] == "word" else "word"))),
            ("fits-exclusive", self._build(p, fits="<")),
            ("no-fallback-cut", self._build(p, fallback=False))
            if p["cut"] == "word"
            else ("strips-trailing-space", self._build(p, strip=True)),
        ]
        if p["count"]:
            other = {"ellipsis": "text", "text": "ellipsis", "raise": "ellipsis"}[p["tiny"]]
            out.append(("short-limit-rule", self._build(dict(p, tiny=other))))
        if p["tiny"] != "raise":
            out.append(("no-negative-check", self._build(p, check=False)))
        return out

    def inputs(self, rng, p, n):
        out = [
            ["", 0],
            ["", 5],
            ["a", 0],
            ["a", 1],
            ["ab", 1],
            ["abc", 2],
            ["abcd", 3],
            ["abcd", 4],
            ["abcdef", 5],
            ["hello world", 11],
            ["hello world", 10],
            ["hello world", 8],
            ["hello world", 6],
            ["hello world", 5],
            ["hello world", 4],
            ["hello world", 3],
            ["hello world", 2],
            ["hello world", 1],
            ["hello world", 0],
            ["the quick brown fox", 12],
            ["the quick brown fox", 13],
            ["the quick brown fox", 9],
            ["a b c d e f", 6],
            ["a b c d e f", 7],
            ["supercalifragilistic", 10],
            ["hi there", 7],
            ["go on and on", 9],
            ["x", -1],
            ["hello world", -2],
            ["ab cd", 2],
        ]
        vocab = ["a", "an", "go", "the", "word", "quick", "brown", "abcdefgh", "it's", "x-y", "7"]
        while len(out) < n:
            text = " ".join(rng.choice(vocab) for _ in range(rng.randint(0, 6)))
            out.append([text, rng.randint(-1, len(text) + 2)])
        return out

    def valid(self, p, args):
        if not (arity(args, 2) and is_str(args[0], alphabet=PRINTABLE) and is_int(args[1])):
            return False
        text = args[0]
        return text.strip(" ") == text and "  " not in text


class ConvertCase(Family):
    name = "convert_case"
    entry = "convert_case"
    aliases = {"convert_case": ["recase", "change_case", "restyle_identifier", "to_case"]}

    STYLES = ("snake", "kebab", "camel", "pascal")

    def sample_params(self, rng):
        return {"acronym": rng.choice(["group", "split"]), "digits": rng.choice(["attach", "separate"])}

    def signature(self, p):
        return "def convert_case(name: str, style: str) -> str"

    def doc(self, p):
        acr = (
            "An uppercase letter right after another uppercase letter starts a new word only if the character "
            "after it is a lowercase letter, so 'HTTPServer' splits into 'HTTP' and 'Server', and 'ABCd' into "
            "'AB' and 'Cd'."
            if p["acronym"] == "group"
            else "An uppercase letter right after another uppercase letter always starts a new word, so 'HTTPServer' "
            "splits into 'H', 'T', 'T', 'P' and 'Server'."
        )
        dig = (
            "A digit never starts a new word in the middle of a run: it continues the word before it, and so "
            "does a lowercase letter right after a digit, so 'utf8Decoder' splits into 'utf8' and 'Decoder', and "
            "'v2beta' is one word."
            if p["digits"] == "attach"
            else "Every maximal run of digits is a word of its own, so 'utf8Decoder' splits into 'utf', '8' and "
            "'Decoder', and 'v2beta' into 'v', '2' and 'beta'."
        )
        return (
            "Convert the identifier `name` to the naming style `style`, one of 'snake', 'kebab', 'camel' and "
            "'pascal'; raise ValueError for any other `style`, whatever `name` is. `name` contains only ASCII "
            "letters, digits, '_' and '-'. First split it into words. '_' and '-' only separate words and are "
            "dropped; a run of them, or one at either end, never makes an empty word. Inside each run of "
            "letters and digits, a new word starts at an uppercase letter right after a lowercase letter or a "
            f"digit. {acr} {dig} Nothing else starts a new word. Then join the words: 'snake' writes every word "
            "in lowercase joined with '_', 'kebab' the same joined with '-', 'pascal' writes every word with its "
            "first character in uppercase and the rest in lowercase, joined with nothing, and 'camel' is like "
            "'pascal' except that the first word is all lowercase. If there are no words, return ''."
        )

    def _rule(self, p, digit_upper=True, caps_run=True, digits_after=True):
        rule = (
            "ch.isupper() and (prev.islower() or prev.isdigit())" if digit_upper else "ch.isupper() and prev.islower()"
        )
        if p["acronym"] == "group":
            if caps_run:
                rule += " or (ch.isupper() and prev.isupper() and nxt.islower())"
        else:
            rule += " or (ch.isupper() and prev.isupper())"
        if p["digits"] == "separate":
            rule += (
                " or ch.isdigit() != prev.isdigit()" if digits_after else " or (ch.isdigit() and not prev.isdigit())"
            )
        return rule

    def _build(self, p, rule=None, keep_empty=False, lower=True, rest=True, guard=True):
        low = ".lower()" if lower else ""
        return src(
            """
            def convert_case(name, style):
                if style not in ("snake", "kebab", "camel", "pascal"):
                    raise ValueError("unknown style")
                words = []
                for chunk in name.replace("-", "_").split("_"):
                    word = ""
                    for i, ch in enumerate(chunk):
                        prev = chunk[i - 1] if i else ""
                        nxt = chunk[i + 1:i + 2]
                        if word and (@RULE@):
                            words.append(word)
                            word = ""
                        word += ch
                    if @END@:
                        words.append(word)
                if style == "snake":
                    return "_".join(w@LOW@ for w in words)
                if style == "kebab":
                    return "-".join(w@LOW@ for w in words)
                caps = [w[:1].upper() + w[1:]@REST@ for w in words]
                if style == "camel"@GUARD@:
                    caps[0] = words[0].lower()
                return "".join(caps)
            """,
            RULE=rule or self._rule(p),
            END="True" if keep_empty else "word",
            LOW=low,
            REST=".lower()" if rest else "",
            GUARD=" and words" if guard else "",
        )

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        acr = r"(?<=[A-Z])(?=[A-Z][a-z])" if p["acronym"] == "group" else r"(?<=[A-Z])(?=[A-Z])"
        dig = r"|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])" if p["digits"] == "separate" else ""
        pattern = r"(?<=[a-z0-9])(?=[A-Z])|" + acr + dig
        return [
            src(
                """
            import re

            def convert_case(name, style):
                joiners = {
                    "snake": lambda ws: "_".join(ws).lower(),
                    "kebab": lambda ws: "-".join(ws).lower(),
                    "pascal": lambda ws: "".join(map(str.capitalize, ws)),
                    "camel": lambda ws: ws[0].lower() + "".join(map(str.capitalize, ws[1:])) if ws else "",
                }
                if style not in joiners:
                    raise ValueError(style)
                spaced = re.sub(@PAT@, " ", name)
                return joiners[style]([w for w in re.split(r"[ _-]+", spaced) if w])
            """,
                PAT=repr(pattern),
            )
        ]

    def misreadings(self, p):
        out = [
            ("acronym-rule", self._build(dict(p, acronym="split" if p["acronym"] == "group" else "group"))),
            ("digit-rule", self._build(dict(p, digits="separate" if p["digits"] == "attach" else "attach"))),
        ]
        if p["digits"] == "attach":
            out.append(("upper-after-digit-continues", self._build(p, rule=self._rule(p, digit_upper=False))))
        else:
            out.append(("digit-run-only-splits-before", self._build(p, rule=self._rule(p, digits_after=False))))
        out.append(("camel-crashes-without-words", self._build(p, guard=False)))
        out.append(("snake-keeps-letter-case", self._build(p, lower=False)))
        if p["acronym"] == "group":
            out.append(("capital-run-is-one-word", self._build(p, rule=self._rule(p, caps_run=False))))
        out.append(("empty-words-from-separators", self._build(p, keep_empty=True)))
        if p["acronym"] == "group":
            out.append(("capitalize-keeps-rest", self._build(p, rest=False)))
        return out[:6]

    def inputs(self, rng, p, n):
        names = [
            "",
            "_",
            "-_-",
            "a",
            "A",
            "aB",
            "Ab",
            "AB",
            "ABc",
            "ABCd",
            "HTTPServer",
            "httpServer",
            "getHTTPResponseCode",
            "XMLHttpRequest",
            "utf8Decoder",
            "v2beta",
            "v2Beta",
            "HTML5Parser",
            "base64Encode",
            "page2of3",
            "2fa",
            "x86_64",
            "my_var_name",
            "my-var-name",
            "__init__",
            "Mixed-Case_name",
            "a--b",
            "userID",
            "IDs",
            "iPhone",
            "A1B2",
            "_leading",
            "trailing_",
            "kebab-case-name",
            "PascalCase",
            "ABC123def",
            "R2D2",
            "ioError",
            "-x",
            "_Foo",
        ]
        out = []
        for k, name in enumerate(names):
            out.append([name, self.STYLES[k % 4]])
            out.append([name, self.STYLES[(k + 1) % 4]])
        out += [["abc", "Snake"], ["abc", "upper"], ["", "title"], ["a_b", ""], ["aB", "camelCase"]]
        parts = [
            "get",
            "Get",
            "HTTP",
            "url",
            "URL",
            "Id",
            "ID",
            "data",
            "Data",
            "v",
            "x",
            "X",
            "ABc",
            "2",
            "10",
            "_",
            "-",
            "__",
            "s",
        ]
        styles = list(self.STYLES) * 3 + ["Camel", "snake_case", "dot"]
        while len(out) < n:
            out.append(["".join(rng.choice(parts) for _ in range(rng.randint(0, 5))), rng.choice(styles)])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_str(args[0], 40, LETTERS + DIGITS + "_-") and is_str(args[1], 20)


class TitleCase(Family):
    name = "title_case"
    entry = "title_case"
    aliases = {"title_case": ["titlecase", "make_title", "headline_case", "capitalize_title"]}

    SMALLS = (
        ("a", "an", "the", "and", "or", "of", "to", "in"),
        ("a", "an", "the", "and", "but", "for", "on", "at", "by"),
        ("a", "the", "of", "in", "on", "with", "and"),
    )

    def sample_params(self, rng):
        return {
            "small": list(rng.choice(self.SMALLS)),
            "ends": rng.choice(["both", "first"]),
            "hyphen": rng.choice(["each", "first"]),
        }

    def signature(self, p):
        return "def title_case(text: str) -> str"

    def doc(self, p):
        small = ", ".join(f"'{w}'" for w in p["small"])
        ends = {
            "both": "; the first and the last word of `text` are capitalized even when they are small",
            "first": "; the first word of `text` is capitalized even when it is small, and no other word, "
            "the last one included, gets this exception",
        }[p["ends"]]
        hyph = (
            "make its first character and every character right after a hyphen uppercase, and all its other "
            "characters lowercase, so 'well-KNOWN' becomes 'Well-Known'"
            if p["hyphen"] == "each"
            else "make its first character uppercase and all its other characters lowercase, including those after "
            "a hyphen, so 'well-KNOWN' becomes 'Well-known'"
        )
        return (
            "Return `text` in title case. `text` holds ASCII letters, digits, spaces, hyphens and apostrophes. "
            "A word is a maximal run of non-space characters, and every space stays exactly where it is. The "
            f"small words are {small}; a word is small if its lowercase form is one of them. Capitalize every "
            f"word, except that small words are written entirely in lowercase{ends}. To capitalize a word, "
            f"{hyph}. Changing case leaves digits, hyphens and apostrophes as they are."
        )

    def _cap(self, p):
        if p["hyphen"] == "each":
            return '"".join(c.upper() if j == 0 or w[j - 1] == "-" else c.lower() for j, c in enumerate(w))'
        return "w[:1].upper() + w[1:].lower()"

    def _ends(self, p, mode="guarded"):
        return {
            "guarded": {"both": "(spots[0], spots[-1]) if spots else ()", "first": "spots[:1]"},
            "crash": {"both": "(spots[0], spots[-1])", "first": "(spots[0],)"},
            "position": {"both": "(0, len(words) - 1)", "first": "(0,)"},
        }[mode][p["ends"]]

    def _build(self, p, test="w.lower()", ends="guarded", cap=None):
        return src(
            """
            def title_case(text):
                words = text.split(" ")
                spots = [i for i, w in enumerate(words) if w]
                ends = @ENDS@
                out = []
                for i, w in enumerate(words):
                    if @TEST@ in @SMALL@ and i not in ends:
                        out.append(w.lower())
                    else:
                        out.append(@CAP@)
                return " ".join(out)
            """,
            TEST=test,
            SMALL=repr(tuple(p["small"])),
            ENDS=self._ends(p, ends),
            CAP=cap or self._cap(p),
        )

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        forced = "n == 0 or n == len(found) - 1" if p["ends"] == "both" else "n == 0"
        cap = (
            '"-".join(part[:1].upper() + part[1:].lower() for part in w.split("-"))'
            if p["hyphen"] == "each"
            else "w.capitalize()"
        )
        return [
            src(
                """
            import re

            def title_case(text):
                found = list(re.finditer(r"[^ ]+", text))
                small = set(@SMALL@)
                pieces, last = [], 0
                for n, m in enumerate(found):
                    w = m.group()
                    if w.lower() in small and not (@FORCED@):
                        new = w.lower()
                    else:
                        new = @CAP@
                    pieces.append(text[last:m.start()])
                    pieces.append(new)
                    last = m.end()
                pieces.append(text[last:])
                return "".join(pieces)
            """,
                SMALL=repr(list(p["small"])),
                FORCED=forced,
                CAP=cap,
            )
        ]

    def misreadings(self, p):
        return [
            ("ends-rule", self._build(dict(p, ends="first" if p["ends"] == "both" else "both"))),
            ("hyphen-rule", self._build(dict(p, hyphen="first" if p["hyphen"] == "each" else "each"))),
            ("crashes-without-words", self._build(p, ends="crash")),
            ("ends-by-position", self._build(p, ends="position")),
            ("case-sensitive-small-words", self._build(p, test="w")),
            ("uses-str-title", self._build(p, cap="w.title()")),
        ]

    def inputs(self, rng, p, n):
        out = [
            [t]
            for t in [
                "",
                " ",
                "a",
                "the",
                "THE",
                "hello",
                "hello world",
                "the lord of the rings",
                "a tale of two cities",
                "war and peace",
                "of mice and men",
                "what it is for",
                "  the  end  ",
                " a ",
                "well-known facts",
                "state-of-the-art design",
                "mother-in-law",
                "don't stop me now",
                "the 3rd man",
                "rock'n'roll in the USA",
                "iPhone and iPad",
                "x-ray of THE heart",
                "-a b-",
                "a--b",
                "o'neil and the sea",
                "THE OF AND",
                "in",
                "go to",
                "the end of",
                "A Day At The Beach",
                "by the way",
                "on and on",
                " the",
            ]
        ]
        vocab = [
            "a",
            "A",
            "an",
            "the",
            "The",
            "THE",
            "of",
            "and",
            "And",
            "or",
            "to",
            "in",
            "on",
            "by",
            "for",
            "with",
            "but",
            "at",
            "war",
            "peace",
            "dOg",
            "it's",
            "3rd",
            "x-ray",
            "in-law",
            "up",
            "BIG",
            "go",
        ]
        while len(out) < n:
            gaps = [" ", " ", " ", "  "]
            text = "".join(rng.choice(vocab) + rng.choice(gaps) for _ in range(rng.randint(1, 6)))
            if rng.random() < 0.7:
                text = text.strip(" ")
            out.append([text])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_str(args[0], 60, LETTERS + DIGITS + " -'")


class MaskDigits(Family):
    name = "mask_digits"
    entry = "mask_digits"
    aliases = {"mask_digits": ["mask_number", "redact_digits", "hide_digits", "obscure_digits"]}

    def sample_params(self, rng):
        return {
            "mask": rng.choice(["*", "#", "X"]),
            "seps": rng.choice(["keep", "drop"]),
            "short": rng.choice(["plain", "full"]),
        }

    def signature(self, p):
        return "def mask_digits(number: str, keep: int) -> str"

    def doc(self, p):
        m = p["mask"]
        short = (
            "If `number` has `keep` or fewer digits, no digit is masked."
            if p["short"] == "plain"
            else "If `number` has `keep` or fewer digits, every digit is masked instead, so a short number is never "
            "shown in full."
        )
        seps = (
            "Separators stay exactly where they are."
            if p["seps"] == "keep"
            else f"Separators are removed, so the result holds only digits and '{m}'."
        )
        return (
            "`number` contains only the digits 0-9 and the separators ' ', '-', '.', '(' and ')'. Replace "
            f"every digit with '{m}' except the last `keep` digits (counting digits only, never separators), "
            f"which stay as they are. {short} {seps} Raise ValueError if `keep` < 0."
        )

    def _build(self, p, cmp=">", first=False, chars=False, check=True):
        guard = 'if keep < 0:\n    raise ValueError("keep must not be negative")' if check else ""
        total = "len(number)" if chars else 'sum(1 for ch in number if ch in "0123456789")'
        masked = "seen >= total - hide" if first else "seen < hide"
        sep = "out.append(ch)" if p["seps"] == "keep" else "pass"
        count_digit = "" if chars else "seen += 1"
        count_any = "seen += 1" if chars else ""
        return src(
            """
            def mask_digits(number, keep):
                @GUARD@
                total = @TOTAL@
                hide = total - keep if total @CMP@ keep else @SHORT@
                out = []
                seen = 0
                for ch in number:
                    if ch in "0123456789":
                        out.append(@MASK@ if @MASKED@ else ch)
                        @COUNT_DIGIT@
                    else:
                        @SEP@
                    @COUNT_ANY@
                return "".join(out)
            """,
            GUARD=guard,
            TOTAL=total,
            CMP=cmp,
            SHORT="total" if p["short"] == "full" else "0",
            MASK=repr(p["mask"]),
            MASKED=masked,
            COUNT_DIGIT=count_digit,
            SEP=sep,
            COUNT_ANY=count_any,
        )

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        return [
            src(
                """
            def mask_digits(number, keep):
                if not keep >= 0:
                    raise ValueError("bad keep")
                digits = [c for c in number if c.isdigit()]
                show = keep if len(digits) > keep else @SHOWN@
                result = []
                for c in reversed(number):
                    if c.isdigit():
                        result.append(c if show > 0 else @MASK@)
                        show -= 1
                    elif @KEEP@:
                        result.append(c)
                return "".join(reversed(result))
            """,
                SHOWN="0" if p["short"] == "full" else "len(digits)",
                MASK=repr(p["mask"]),
                KEEP=str(p["seps"] == "keep"),
            )
        ]

    def misreadings(self, p):
        out = [
            ("short-number-rule", self._build(dict(p, short="plain" if p["short"] == "full" else "full"))),
            ("separator-rule", self._build(dict(p, seps="drop" if p["seps"] == "keep" else "keep"))),
            ("keeps-first-digits", self._build(p, first=True)),
            ("counts-separators", self._build(p, chars=True)),
            ("no-negative-check", self._build(p, check=False)),
        ]
        if p["short"] == "full":
            out.insert(2, ("short-means-fewer", self._build(p, cmp=">=")))
        return out

    def inputs(self, rng, p, n):
        out = [
            ["", 0],
            ["", 4],
            ["1", 0],
            ["1", 1],
            ["12", 1],
            ["1234", 4],
            ["12345", 4],
            ["123", 4],
            ["1234 5678", 4],
            ["4111-1111-1111-1234", 4],
            ["(555) 123-4567", 4],
            ["555.123.4567", 2],
            ["12-34", 3],
            ["12-34", 4],
            ["12-34", 5],
            ["--", 0],
            ["  ", 2],
            ["9", 1],
            ["0000", 2],
            ["12 34 56", 0],
            ["123", -1],
            ["1-2-3", 2],
            ["(12)", 1],
            ["98.76", 4],
            ["1 2", 1],
        ]
        while len(out) < n:
            s = "".join(rng.choice("0123456789" * 3 + " -.()") for _ in range(rng.randint(0, 16)))
            out.append([s, rng.choice([-1, 0, 1, 2, 3, 4, 4, 5, 6, 8])])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_str(args[0], 40, DIGITS + " -.()") and is_int(args[1])


class FillTemplate(Family):
    name = "fill_template"
    entry = "fill_template"
    aliases = {"fill_template": ["render_template", "expand_template", "substitute_fields", "format_template"]}

    def sample_params(self, rng):
        return {"missing": rng.choice(["raise", "keep", "empty"]), "escape": rng.random() < 0.5}

    def signature(self, p):
        return "def fill_template(template: str, values: dict[str, str]) -> str"

    def doc(self, p):
        esc = (
            "'{{' stands for a literal '{' and '}}' for a literal '}'. Read `template` from left to right; at "
            "each position '{{' and '}}' are recognised before a placeholder, so '{{a}}' gives the text '{a}' "
            "and '{{{a}}}' gives '{', the value for a, then '}'."
            if p["escape"]
            else "Braces have no escape: '{{' and '}}' are malformed."
        )
        miss = {
            "raise": (
                "If a placeholder's name is not a key of `values`, raise KeyError. A malformed `template` "
                "raises ValueError even when it also has a missing name."
            ),
            "keep": (
                "If a placeholder's name is not a key of `values`, leave the placeholder in the result as "
                "it is, braces included."
            ),
            "empty": "If a placeholder's name is not a key of `values`, replace the placeholder with nothing.",
        }
        return (
            "Fill in `template` from `values`, a dict from names to strings. A placeholder is '{', then a name "
            "of one or more ASCII letters, digits or underscores, then '}'. It is replaced by the string "
            "`values` maps its name to, inserted as is: inserted text is never scanned again. "
            + esc
            + " Any other '{' or '}' makes `template` malformed: raise ValueError. "
            + miss[p["missing"]]
        )

    def _pattern(self, p, lenient=False):
        pat = (r"\{[^{}]*\}" if lenient else r"\{[A-Za-z0-9_]+\}") + r"|[{}]|[^{}]+"
        return (r"\{\{|\}\}|" + pat) if p["escape"] else pat

    def _build(self, p, lenient=False, lazy=False, unescape=True, close_check=True):
        check = (
            'if "{" in tokens or "}" in tokens:' if close_check else 'if "{" in tokens:'
        ) + '\n    raise ValueError("malformed braces")'
        lazy_check = 'if tok in ("{", "}"):\n    raise ValueError("malformed braces")' if lazy else ""
        if p["escape"]:
            lit = ('"{{"', '"}}"') if not unescape else ('"{"', '"}"')
            head = (
                f'if tok == "{{{{":\n    out.append({lit[0]})\nelif tok == "}}}}":\n    out.append({lit[1]})\n'
                'elif tok[0] == "{":'
            )
        else:
            head = 'if tok[0] == "{":'
        missing = {"raise": "raise KeyError(name)", "keep": "out.append(tok)", "empty": "pass"}[p["missing"]]
        return src(
            """
            import re

            def fill_template(template, values):
                tokens = re.findall(@PAT@, template)
                @CHECK@
                out = []
                for tok in tokens:
                    @LAZY@
                    @HEAD@
                        name = tok[1:-1]
                        if name in values:
                            out.append(values[name])
                        else:
                            @MISSING@
                    else:
                        out.append(tok)
                return "".join(out)
            """,
            PAT=repr(self._pattern(p, lenient)),
            CHECK="" if lazy else check,
            LAZY=lazy_check,
            HEAD=head,
            MISSING=missing,
        )

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        missing = {
            "raise": "if absent is None:\n    absent = key",
            "keep": 'out.append("{" + key + "}")',
            "empty": "pass",
        }[p["missing"]]
        return [
            src(
                """
            def fill_template(template, values):
                allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
                out, absent = [], None
                i, n = 0, len(template)
                while i < n:
                    two = template[i:i + 2]
                    if @ESC@ and two in ("{{", "}}"):
                        out.append(two[0])
                        i += 2
                        continue
                    ch = template[i]
                    if ch == "}":
                        raise ValueError("stray closing brace")
                    if ch == "{":
                        j = i + 1
                        while j < n and template[j] in allowed:
                            j += 1
                        if j == i + 1 or j == n or template[j] != "}":
                            raise ValueError("bad placeholder")
                        key = template[i + 1:j]
                        if key in values:
                            out.append(values[key])
                        else:
                            @MISSING@
                        i = j + 1
                        continue
                    out.append(ch)
                    i += 1
                if absent is not None:
                    raise KeyError(absent)
                return "".join(out)
            """,
                ESC=str(p["escape"]),
                MISSING=missing,
            )
        ]

    def misreadings(self, p):
        other = {"raise": "keep", "keep": "empty", "empty": "keep"}[p["missing"]]
        out = [
            ("missing-name-rule", self._build(dict(p, missing=other))),
            ("escape-rule", self._build(dict(p, escape=not p["escape"]))),
        ]
        if p["missing"] == "raise":
            out.append(("first-error-wins", self._build(p, lazy=True)))
        out.append(("lenient-names", self._build(p, lenient=True)))
        if p["escape"]:
            out.append(("escapes-kept-doubled", self._build(p, unescape=False)))
        out.append(("stray-close-is-literal", self._build(p, close_check=False)))
        return out

    def inputs(self, rng, p, n):
        out = [
            ["", {}],
            ["hello", {}],
            ["{a}", {"a": "1"}],
            ["{a}", {}],
            ["{a}{b}", {"a": "x", "b": "y"}],
            ["Hi {name}!", {"name": "Bo"}],
            ["Hi {name}!", {}],
            ["{a} {b}", {"a": "1"}],
            ["{", {}],
            ["}", {}],
            ["{}", {"": "e"}],
            ["{a b}", {"a b": "x"}],
            ["{{a}}", {"a": "1"}],
            ["{{{a}}}", {"a": "1"}],
            ["{{", {}],
            ["}}", {}],
            ["{a}}", {"a": "1"}],
            ["{{a}", {"a": "1"}],
            ["{a", {"a": "1"}],
            ["a}", {}],
            ["{x} {", {}],
            ["{x} }", {"x": "1"}],
            ["{a}", {"a": "{b}", "b": "2"}],
            ["{A_1}", {"A_1": "ok"}],
            ["{a-b}", {"a-b": "x"}],
            ["x{y}z", {"y": ""}],
            ["{{}}", {}],
            ["a}}b", {}],
            ["{q} {{", {"q": "1"}],
            ["{zz} }", {"a": "1"}],
        ]
        pieces = ["ab", " ", "x", "{a}", "{b}", "{name}", "{a}", "{{", "}}", "{", "}", "{}", "{ a }", "-"]
        vals = ["1", "", "Bo", "{a}", "}{", "x y"]
        while len(out) < n:
            template = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 5)))
            values = {k: rng.choice(vals) for k in ["a", "b", "name", "z"] if rng.random() < 0.5}
            out.append([template, values])
        return out

    def valid(self, p, args):
        if not (arity(args, 2) and is_str(args[0], 60) and isinstance(args[1], dict) and len(args[1]) <= 10):
            return False
        return all(is_str(k, 12) and is_str(v, 20) for k, v in args[1].items())


class JoinWords(Family):
    name = "join_words"
    entry = "join_words"
    aliases = {"join_words": ["human_join", "join_list", "list_phrase", "format_series"]}

    def sample_params(self, rng):
        return {
            "oxford": rng.random() < 0.5,
            "conj": rng.choice(["and", "or"]),
            "one_more": rng.choice(["other", "show"]),
        }

    def signature(self, p):
        return "def join_words(words: list[str], max_shown: int) -> str"

    def doc(self, p):
        c = p["conj"]
        limit = (
            "when there are more than `max_shown` words, only the first `max_shown` are kept and one more "
            "item is added after them: 'N others', where N is how many words were left out ('1 other' when "
            "N is 1)"
            if p["one_more"] == "other"
            else "when there are at least `max_shown` + 2 words, only the first `max_shown` are kept and one more "
            "item is added after them: 'N others', where N is how many words were left out (with exactly "
            "`max_shown` + 1 words, all of them are kept)"
        )
        three = (
            f"are separated by ', ', with ', {c} ' before the last item, as in 'a, b, {c} c'"
            if p["oxford"]
            else f"are separated by ', ', except ' {c} ' (no comma) before the last item, as in 'a, b {c} c'"
        )
        return (
            f"Join `words` into an English list. The items to join are the words of `words` in order, except "
            f"that {limit}. Join the items: no items give '', a single item is returned alone, two items give "
            f"'x {c} y' (never with a comma), and three or more {three}. Raise ValueError if `max_shown` < 1 "
            "(this check comes first)."
        )

    def _build(self, p, pair=True, plural=False, in_limit=False, check=True):
        guard = 'if max_shown < 1:\n    raise ValueError("max_shown must be at least 1")' if check else ""
        thresh = "0" if p["one_more"] == "other" else "1"
        if p["one_more"] == "other" and not plural:
            label = 'str(n) + (" other" if n == 1 else " others")'
        else:
            label = 'str(n) + " others"'
        shown = "max_shown - 1" if in_limit else "max_shown"
        pair_code = f'if len(items) == 2:\n    return items[0] + " {p["conj"]} " + items[1]' if pair else ""
        last = (", " if p["oxford"] else " ") + p["conj"] + " "
        return src(
            """
            def join_words(words, max_shown):
                @GUARD@
                items = list(words)
                if len(words) - max_shown > @THRESH@:
                    n = len(words) - @SHOWN@
                    items = items[:@SHOWN@] + [@LABEL@]
                if not items:
                    return ""
                if len(items) == 1:
                    return items[0]
                @PAIR@
                return ", ".join(items[:-1]) + @LAST@ + items[-1]
            """,
            GUARD=guard,
            THRESH=thresh,
            SHOWN=shown,
            LABEL=label,
            PAIR=pair_code,
            LAST=repr(last),
        )

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        rule = "rest > 0" if p["one_more"] == "other" else "rest > 1"
        return [
            src(
                """
            def join_words(words, max_shown):
                if not max_shown >= 1:
                    raise ValueError("bad max_shown")
                rest = len(words) - max_shown
                if @RULE@:
                    parts = words[:max_shown] + ["%d other%s" % (rest, "" if rest == 1 else "s")]
                else:
                    parts = words[:]
                text = ""
                for idx, part in enumerate(parts):
                    if idx == 0:
                        text = part
                    elif idx < len(parts) - 1:
                        text += ", " + part
                    else:
                        text += (@OX@ if len(parts) > 2 else " ") + @CONJ@ + " " + part
                return text
            """,
                RULE=rule,
                OX=repr("," if p["oxford"] else "") + ' + " "',
                CONJ=repr(p["conj"]),
            )
        ]

    def misreadings(self, p):
        out = [
            ("oxford-rule", self._build(dict(p, oxford=not p["oxford"]))),
            ("one-left-out-rule", self._build(dict(p, one_more="show" if p["one_more"] == "other" else "other"))),
            ("others-item-counts-toward-max", self._build(p, in_limit=True)),
            ("no-max-check", self._build(p, check=False)),
        ]
        if p["oxford"]:
            out.insert(1, ("comma-between-two", self._build(p, pair=False)))
        if p["one_more"] == "other":
            out.append(("always-plural", self._build(p, plural=True)))
        return out

    def inputs(self, rng, p, n):
        out = [
            [[], 1],
            [[], 3],
            [["a"], 1],
            [["a", "b"], 1],
            [["a", "b"], 2],
            [["a", "b", "c"], 1],
            [["a", "b", "c"], 2],
            [["a", "b", "c"], 3],
            [["a", "b", "c", "d"], 2],
            [["a", "b", "c", "d"], 3],
            [["ann", "bob", "cy", "dee", "eve"], 2],
            [["x"], 0],
            [["x"], -1],
            [[], 0],
            [["red", "green", "blue"], 5],
            [["a", "b", "c", "d", "e", "f"], 4],
            [["a", "b", "c", "d"], 1],
            [["tea", "milk"], 5],
            [["a", "b", "c", "d", "e"], 3],
        ]
        vocab = ["a", "b", "c", "ann", "bob", "cy", "tea", "milk", "Red", "x"]
        while len(out) < n:
            words = [rng.choice(vocab) for _ in range(rng.randint(0, 7))]
            out.append([words, rng.randint(-1, len(words) + 1)])
        return out

    def valid(self, p, args):
        return (
            arity(args, 2)
            and isinstance(args[0], list)
            and len(args[0]) <= 20
            and all(is_str(w, 12, LETTERS) and w for w in args[0])
            and is_int(args[1])
        )


class AlignColumns(Family):
    name = "align_columns"
    entry = "align_columns"
    aliases = {"align_columns": ["format_table", "pad_columns", "layout_rows", "align_table"]}

    def sample_params(self, rng):
        return {
            "sep": rng.choice([" | ", "  ", " "]),
            "odd": rng.choice(["right", "left"]),
            "trim": rng.random() < 0.5,
        }

    def signature(self, p):
        return "def align_columns(rows: list[list[str]], spec: str) -> list[str]"

    def doc(self, p):
        trim = (
            "then remove every trailing space from the line"
            if p["trim"]
            else "and keep the line exactly as built, trailing spaces included"
        )
        return (
            "Lay out `rows` (a list of rows, each a list of cell strings) as text, one line per row, and return "
            "the lines as a list ([] when `rows` is empty). `spec` has one letter per column: 'l' (left), 'r' "
            "(right) or 'c' (center). A column is as wide as its longest cell. Pad each cell with spaces to its "
            "column's width: 'l' puts all the padding on the right, 'r' all on the left, and 'c' splits it "
            f"evenly, with the extra space on the {p['odd']} when the padding is odd. Join a row's padded cells "
            f"with '{p['sep']}', {trim}. Raise ValueError if `spec` holds any character other than 'l', 'r' and "
            "'c', or if any row does not have exactly as many cells as `spec` has letters."
        )

    def _build(self, p, center=None, last_pad=True, row_check=True, default=True):
        left = "pad // 2" if p["odd"] == "right" else "pad - pad // 2"
        center = center or f'" " * ({left}) + cell + " " * (pad - ({left}))'
        rows_guard = (
            'if any(len(row) != len(spec) for row in rows):\n    raise ValueError("wrong number of cells")'
            if row_check
            else ""
        )
        last = "if k == len(row) - 1:\n    cells.append(cell)\n    continue" if not last_pad else ""
        return src(
            """
            def align_columns(rows, spec):
                if any(ch not in "lrc" for ch in spec):
                    raise ValueError("bad spec")
                @ROWS@
                widths = [@WIDTH@ for k in range(len(spec))]
                lines = []
                for row in rows:
                    cells = []
                    for k, cell in enumerate(row):
                        pad = widths[k] - len(cell)
                        @LAST@
                        if spec[k] == "l":
                            cells.append(cell + " " * pad)
                        elif spec[k] == "r":
                            cells.append(" " * pad + cell)
                        else:
                            cells.append(@CENTER@)
                    line = @SEP@.join(cells)
                    lines.append(@LINE@)
                return lines
            """,
            ROWS=rows_guard,
            LAST=last,
            CENTER=center,
            SEP=repr(p["sep"]),
            WIDTH="max([len(row[k]) for row in rows], default=0)" if default else "max(len(row[k]) for row in rows)",
            LINE='line.rstrip(" ")' if p["trim"] else "line",
        )

    def reference(self, p):
        return self._build(p)

    def variants(self, p):
        center = (
            'f"{cell:^{w}}"'
            if p["odd"] == "right"
            else 'f"{cell:^{w}}" if (w - len(cell)) % 2 == 0 else " " + f"{cell:^{w - 1}}"'
        )
        return [
            src(
                """
            def align_columns(rows, spec):
                if not set(spec) <= {"l", "r", "c"}:
                    raise ValueError("spec")
                for row in rows:
                    if len(row) != len(spec):
                        raise ValueError("row")
                widths = [max(len(c) for c in col) for col in zip(*rows)]
                out = []
                for row in rows:
                    parts = []
                    for cell, w, how in zip(row, widths, spec):
                        if how == "l":
                            parts.append(f"{cell:<{w}}")
                        elif how == "r":
                            parts.append(f"{cell:>{w}}")
                        else:
                            parts.append(@CENTER@)
                    text = @SEP@.join(parts)
                    if @TRIM@:
                        while text.endswith(" "):
                            text = text[:-1]
                    out.append(text)
                return out
            """,
                CENTER=center,
                SEP=repr(p["sep"]),
                TRIM=str(p["trim"]),
            )
        ]

    def misreadings(self, p):
        return [
            ("odd-padding-side", self._build(dict(p, odd="left" if p["odd"] == "right" else "right"))),
            ("trailing-space-rule", self._build(dict(p, trim=not p["trim"]))),
            ("uses-str-center", self._build(p, center="cell.center(widths[k])")),
            ("last-column-unpadded", self._build(p, last_pad=False)),
            ("no-row-length-check", self._build(p, row_check=False)),
            ("fails-on-no-rows", self._build(p, default=False)),
        ]

    def inputs(self, rng, p, n):
        out = [
            [[], "l"],
            [[], ""],
            [[], "x"],
            [[[]], ""],
            [[["a"]], "l"],
            [[["a"], ["bbb"]], "l"],
            [[["a"], ["bbb"]], "r"],
            [[["a"], ["bbbb"]], "c"],
            [[["ab"], ["abcde"]], "c"],
            [[["a"], ["abc"]], "c"],
            [[["a", "b"], ["ccc", "dd"]], "lr"],
            [[["x", "y"], ["long", "z"]], "cl"],
            [[["a", "b"]], "l"],
            [[["a"], ["b", "c"]], "l"],
            [[["a"]], "L"],
            [[["a"]], "x"],
            [[["a", "b", "c"]], "lr"],
            [[["name", "qty"], ["apple", "3"], ["fig", "12"]], "lr"],
            [[["a "], ["b"]], "l"],
            [[["", "a"], ["bb", ""]], "cc"],
            [[["id", "x"], ["1", "yy"]], "rc"],
            [[["ab", "c"], ["d", "efgh"]], "cc"],
        ]
        cells = ["", "a", "ab", "abc", "abcd", "x y", "12", "3", "fig", "apple", "b "]
        while len(out) < n:
            ncol = rng.randint(0, 3)
            spec = "".join(rng.choice("lrcc") for _ in range(ncol))
            rows = [[rng.choice(cells) for _ in range(ncol)] for _ in range(rng.randint(0, 4))]
            if rows and rng.random() < 0.1:
                rows[-1] = rows[-1] + ["z"]
            if rng.random() < 0.05:
                spec += rng.choice("xR")
            out.append([rows, spec])
        return out

    def valid(self, p, args):
        if not (arity(args, 2) and isinstance(args[0], list) and len(args[0]) <= 8 and is_str(args[1], 10)):
            return False
        return all(
            isinstance(row, list) and len(row) <= 10 and all(is_str(c, 12, LETTERS + DIGITS + " .-") for c in row)
            for row in args[0]
        )
