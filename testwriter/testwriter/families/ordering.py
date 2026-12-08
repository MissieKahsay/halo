"""Families over lists, ordering and grouping: ranks, de-duplication, window sums, peaks, monotone runs, round-robin
merges, flattening to a depth and grouping consecutive runs."""

from __future__ import annotations

import string
import textwrap

from ..core import Family, arity, is_int, is_int_list, is_str, src

TEXT = string.ascii_letters + string.digits + " "


class RankScores(Family):
    name = "rank_scores"
    entry = "rank_scores"
    aliases = {"rank_scores": ["score_ranks", "assign_places", "ranks_of", "place_scores"]}

    TIES = ["dense", "standard", "modified", "ordinal"]

    def sample_params(self, rng):
        return {"tie": rng.choice(self.TIES), "higher": rng.random() < 0.5}

    def signature(self, p):
        return "def rank_scores(scores: list[int], places: int) -> list[int]"

    def doc(self, p):
        a, b, c = (90, 80, 70) if p["higher"] else (70, 80, 90)
        better = (
            "A higher score is better: the largest value is best."
            if p["higher"]
            else "A lower score is better: the smallest value is best."
        )
        tie = {
            "dense": (
                "Equal scores share a rank, which is 1 plus the number of distinct values in `scores` that "
                f"are better than theirs, so ranks have no gaps: [{a}, {b}, {b}, {c}] is ranked [1, 2, 2, 3]."
            ),
            "standard": (
                "Equal scores share a rank, which is 1 plus the number of elements with a better score, so "
                f"a gap follows each tie: [{a}, {b}, {b}, {c}] is ranked [1, 2, 2, 4]."
            ),
            "modified": (
                "Equal scores share a rank, which is the number of elements whose score is better than or "
                "equal to theirs, themselves included, so a gap comes before each tie and two scores tied "
                f"for best both get rank 2: [{a}, {b}, {b}, {c}] is ranked [1, 3, 3, 4]."
            ),
            "ordinal": (
                "Every element gets a different rank, from 1 for the best up to the number of elements "
                "for the worst; among equal scores, the one that comes earlier in `scores` gets the smaller "
                f"rank, so [{b}, {a}, {b}] is ranked [2, 1, 3]."
            ),
        }[p["tie"]]
        return (
            "Rank the elements of `scores`. Return a list of ints of the same length whose element at index i is "
            "the rank of the score at index i, so the result follows the input order and is not sorted. "
            f"{better} {tie} Only ranks 1 to `places` are awarded: an element whose rank is greater than "
            "`places` gets 0 instead. An empty `scores` gives []. Raise ValueError if `places` < 1, even when "
            "`scores` is empty."
        )

    def _rank(self, p):
        rank = {
            "dense": "1 + len({t for t in scores if t CMP s})",
            "standard": "1 + sum(1 for t in scores if t CMP s)",
            "modified": "sum(1 for t in scores if t CMP s or t == s)",
            "ordinal": "1 + sum(1 for t in scores if t CMP s) + sum(1 for t in scores[:i] if t == s)",
        }[p["tie"]]
        return rank.replace("CMP", ">" if p["higher"] else "<")

    def reference(self, p, rank=None):
        return src(
            """
            def rank_scores(scores, places):
                if places < 1:
                    raise ValueError("places must be at least 1")
                ranks = []
                for i, s in enumerate(scores):
                    r = @RANK@
                    ranks.append(r if r <= places else 0)
                return ranks
            """,
            RANK=rank or self._rank(p),
        )

    def variants(self, p):
        key = "-scores[i]" if p["higher"] else "scores[i]"
        rank = {
            "dense": "g + 1",
            "standard": "done + 1",
            "modified": "done + len(members)",
            "ordinal": "done + j + 1",
        }[p["tie"]]
        v1 = src(
            """
            from itertools import groupby

            def rank_scores(scores, places):
                if not places >= 1:
                    raise ValueError("bad places")
                order = sorted(range(len(scores)), key=lambda i: (@KEY@, i))
                ranks = [0] * len(scores)
                done = 0
                for g, (_, grp) in enumerate(groupby(order, key=lambda i: scores[i])):
                    members = list(grp)
                    for j, i in enumerate(members):
                        ranks[i] = @RANK@
                    done += len(members)
                return [0 if r > places else r for r in ranks]
            """,
            KEY=key,
            RANK=rank,
        )
        if p["higher"]:
            better, at_least, dbetter = (
                "len(asc) - bisect.bisect_right(asc, s)",
                "len(asc) - bisect.bisect_left(asc, s)",
                "len(distinct) - bisect.bisect_right(distinct, s)",
            )
        else:
            better, at_least, dbetter = (
                "bisect.bisect_left(asc, s)",
                "bisect.bisect_right(asc, s)",
                "bisect.bisect_left(distinct, s)",
            )
        rank2 = {
            "dense": "1 + " + dbetter,
            "standard": "1 + " + better,
            "modified": at_least,
            "ordinal": "1 + " + better + " + seen.get(s, 0)",
        }[p["tie"]]
        v2 = src(
            """
            import bisect

            def rank_scores(scores, places):
                if places <= 0:
                    raise ValueError("bad places")
                asc = sorted(scores)
                distinct = sorted(set(scores))
                out = []
                seen = {}
                for s in scores:
                    r = @RANK@
                    out.append(r * (r <= places))
                    seen[s] = seen.get(s, 0) + 1
                return out
            """,
            RANK=rank2,
        )
        return [v1, v2]

    def misreadings(self, p):
        siblings = {
            "dense": ["standard", "modified"],
            "standard": ["dense", "modified"],
            "modified": ["standard", "dense"],
            "ordinal": ["standard"],
        }[p["tie"]]
        ref = self.reference(p)
        out = [("ties-as-" + t, self.reference(dict(p, tie=t))) for t in siblings]
        out.append(("direction", self.reference(dict(p, higher=not p["higher"]))))
        out.append(("cutoff-exclusive", ref.replace("r if r <= places else 0", "r if r < places else 0")))
        if p["tie"] == "ordinal":
            out.append(("later-first", ref.replace("scores[:i]", "scores[i + 1:]")))
        else:
            out.append(
                (
                    "awards-places-elements",
                    src(
                        """
                def rank_scores(scores, places):
                    if places < 1:
                        raise ValueError("places must be at least 1")
                    ranks = [@RANK@ for i, s in enumerate(scores)]
                    order = sorted(range(len(scores)), key=lambda i: (ranks[i], i))
                    awarded = order[:places]
                    return [ranks[i] if i in awarded else 0 for i in range(len(scores))]
                """,
                        RANK=self._rank(p),
                    ),
                )
            )
        out.append(
            (
                "no-places-check",
                ref.replace('    if places < 1:\n        raise ValueError("places must be at least 1")\n', ""),
            )
        )
        return out

    def inputs(self, rng, p, n):
        out = [
            [[], 1],
            [[], 0],
            [[5], 1],
            [[5, 5], 1],
            [[3, 1, 2], 3],
            [[90, 80, 80, 70], 4],
            [[70, 80, 80, 90], 4],
            [[90, 80, 80, 70], 2],
            [[70, 80, 80, 90], 2],
            [[90, 80, 80, 70], 3],
            [[70, 80, 80, 90], 3],
            [[80, 90, 80], 2],
            [[80, 70, 80], 2],
            [[1, 1, 1], 2],
            [[2, 1, 2, 1], 1],
            [[0, -1, -1, 3, 3, 3], 4],
            [[4, 4, 2, 2, 9], 3],
            [[-2, 7], 1],
            [[1, 2, 3], 0],
            [[1, 2, 3], -1],
            [[3, 3, 1], 1],
        ]
        while len(out) < n:
            hi = rng.choice([2, 4, 9])
            scores = [rng.randint(-1, hi) for _ in range(rng.randint(0, 8))]
            places = rng.choice([-1, 0, 1, 2, 2, 3, 3, 4, 5, 9])
            out.append([scores, places])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_int_list(args[0]) and is_int(args[1], -100, 100)


class DedupeBy(Family):
    name = "dedupe_by"
    entry = "dedupe_by"
    aliases = {"dedupe_by": ["limit_per_key", "cap_duplicates", "unique_by_key", "dedupe_strings"]}

    KEYS = {"lower": "s.lower()", "strip": 's.strip(" ")', "both": 's.strip(" ").lower()'}

    def sample_params(self, rng):
        return {
            "key": rng.choice(["lower", "strip", "both"]),
            "keep": rng.choice(["first", "last"]),
            "order": rng.choice(["input", "grouped"]),
        }

    def signature(self, p):
        return "def dedupe_by(items: list[str], limit: int) -> list[str]"

    def doc(self, p):
        key = {
            "lower": (
                "the string with every letter lowercased, so 'Ab' and 'aB' are duplicates, but 'ab' and "
                "' ab' are not (spaces always count)"
            ),
            "strip": (
                "the string with its leading and trailing spaces removed and its case kept, so ' ab ' and "
                "'ab' are duplicates, but 'Ab' and 'ab' are not, and neither are 'a b' and 'ab'"
            ),
            "both": (
                "the string with its leading and trailing spaces removed and every letter lowercased, so "
                "' Ab' and 'aB ' are duplicates, but 'a b' and 'ab' are not"
            ),
        }[p["key"]]
        x = {"lower": "'A'", "strip": "' a'", "both": "' A'"}[p["key"]]
        keep = (
            "the `limit` that come first in `items` are kept and later ones are dropped"
            if p["keep"] == "first"
            else "the `limit` that come last in `items` are kept and earlier ones are dropped"
        )
        order = (
            "Return the kept strings in the order they have in `items`."
            if p["order"] == "input"
            else "Return the kept strings grouped by key: the groups are ordered by where each key first appears in "
            "`items` (dropped strings count for this), and within a group the strings keep their order in "
            "`items`."
        )
        result = {
            ("first", "input"): f"['a', 'b', {x}]",
            ("first", "grouped"): f"['a', {x}, 'b']",
            ("last", "input"): f"['b', {x}, 'a']",
            ("last", "grouped"): f"[{x}, 'a', 'b']",
        }[(p["keep"], p["order"])]
        return (
            "`items` is a list of strings made only of ASCII letters, digits and spaces. Two strings are "
            f"duplicates when they have the same key, and the key of a string is {key}. Keep at most `limit` "
            f"strings with each key: {keep}. {order} Each kept string is returned exactly as it is in `items`, "
            f"not as its key; for example ['a', 'b', {x}, 'a'] with `limit` 2 gives {result}. An empty `items` "
            "gives []. Raise ValueError if `limit` < 1, even when `items` is empty."
        )

    def reference(self, p, key=None, pick=None):
        if pick is None:
            pick = "idx[:limit]" if p["keep"] == "first" else "idx[-limit:]"
        order = (
            "picks = sorted(i for g in groups for i in g)"
            if p["order"] == "input"
            else "picks = [i for g in groups for i in g]"
        )
        return src(
            """
            def dedupe_by(items, limit):
                if limit < 1:
                    raise ValueError("limit must be at least 1")
                where = {}
                for i, s in enumerate(items):
                    where.setdefault(@KEY@, []).append(i)
                groups = sorted(where.values(), key=lambda idx: idx[0])
                groups = [@PICK@ for idx in groups]
                @ORDER@
                return [items[i] for i in picks]
            """,
            KEY=key or self.KEYS[p["key"]],
            PICK=pick,
            ORDER=order,
        )

    def variants(self, p):
        key = {"lower": "s.casefold()", "strip": "s.strip()", "both": "s.lower().strip()"}[p["key"]]
        scan = "range(len(items))" if p["keep"] == "first" else "range(len(items) - 1, -1, -1)"
        finish = (
            "return [s for s, ok in zip(items, kept) if ok]"
            if p["order"] == "input"
            else """
            keys = []
            for s in items:
                if key(s) not in keys:
                    keys.append(key(s))
            return [s for k in keys for s, ok in zip(items, kept) if ok and key(s) == k]
            """
        )
        return [
            src(
                """
            def dedupe_by(items, limit):
                if not limit >= 1:
                    raise ValueError("bad limit")

                def key(s):
                    return @KEY@

                count = {}
                kept = [False] * len(items)
                for i in @SCAN@:
                    k = key(items[i])
                    if count.get(k, 0) < limit:
                        count[k] = count.get(k, 0) + 1
                        kept[i] = True
                @FINISH@
            """,
                KEY=key,
                SCAN=scan,
                FINISH=finish,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        first = p["keep"] == "first"
        out = [
            ("keep-rule", self.reference(dict(p, keep="last" if first else "first"))),
            ("order-rule", self.reference(dict(p, order="grouped" if p["order"] == "input" else "input"))),
            ("limit-counts-extra-copies", self.reference(p, pick="idx[:limit + 1]" if first else "idx[-limit - 1:]")),
            (
                "returns-keys",
                ref.replace(
                    "return [items[i] for i in picks]",
                    "return [" + self.KEYS[p["key"]].replace("s.", "items[i].", 1) + " for i in picks]",
                ),
            ),
        ]
        if p["key"] == "lower":
            out.append(("also-strips", self.reference(p, key=self.KEYS["both"])))
        else:
            fold = ".lower()" if p["key"] == "both" else ""
            out.append(("removes-inner-spaces", self.reference(p, key='s.replace(" ", "")' + fold)))
        out.append(
            (
                "no-limit-check",
                ref.replace('    if limit < 1:\n        raise ValueError("limit must be at least 1")\n', ""),
            )
        )
        return out

    def inputs(self, rng, p, n):
        out = [
            [[], 1],
            [[], 0],
            [["a"], 1],
            [["a", "A"], 1],
            [["a", "b", "A"], 1],
            [["a", "b", " a"], 1],
            [["a", "b", " A"], 1],
            [["a", "b", "A", "a"], 2],
            [["a", "b", " a", "a"], 2],
            [["a", "b", " A", "a"], 2],
            [[" a", "a ", "a"], 1],
            [["Ab", " ab", "AB ", "b"], 2],
            [["", " ", "  "], 1],
            [["x y", "xy", "X Y"], 1],
            [["b", "a", "B", "A"], 1],
            [["a", "b", "a", "b"], 1],
            [["Go", "go ", " GO", "Go"], 3],
            [["a", "b"], 0],
            [["a", "a"], -1],
        ]
        vocab = ["a", "A", " a", "a ", "A ", "b", "B", " b", "ab", "Ab", "a b", "AB", "", " ", "x1", "X1 "]
        while len(out) < n:
            items = [rng.choice(vocab) for _ in range(rng.randint(0, 9))]
            out.append([items, rng.choice([-1, 0, 1, 1, 1, 2, 2, 3])])
        return out

    def valid(self, p, args):
        return (
            arity(args, 2)
            and isinstance(args[0], list)
            and len(args[0]) <= 40
            and all(is_str(s, alphabet=TEXT) for s in args[0])
            and is_int(args[1], -100, 100)
        )


class SlidingSums(Family):
    name = "sliding_sums"
    entry = "sliding_sums"
    aliases = {"sliding_sums": ["window_sums", "rolling_sums", "moving_totals", "windowed_sums"]}

    def sample_params(self, rng):
        return {"anchor": rng.choice(["start", "end"]), "partial": rng.choice(["keep", "drop"])}

    def signature(self, p):
        return "def sliding_sums(values: list[int], size: int, step: int) -> list[int]"

    def doc(self, p):
        keep = p["partial"] == "keep"
        if p["anchor"] == "start":
            place = (
                "Windows are placed from the left: the first starts at index 0 and each next one starts `step` "
                "positions after the previous one, for as long as its start is an index of `values`. A window "
                "starting at index i holds the elements at indices i to i + `size` - 1, cut short by the end of "
                "`values`."
            )
            ex = "[6, 12, 11]" if keep else "[6, 12]"
        else:
            place = (
                "Windows are placed from the right: the last one ends at the last element of `values` and each "
                "earlier one ends `step` positions before the one after it, for as long as its end is an index of "
                "`values`. A window ending at index j holds the elements at indices j - `size` + 1 to j, cut "
                "short by the start of `values`."
            )
            ex = "[3, 9, 15]" if keep else "[9, 15]"
        part = (
            "A window that is cut short holds fewer than `size` elements and is still summed."
            if keep
            else "A window that is cut short, holding fewer than `size` elements, is left out."
        )
        return (
            "Return the sums of windows of `size` consecutive elements of `values`, as a list of ints. "
            f"{place} {part} The sums are listed from the leftmost window to the rightmost; for example "
            f"[1, 2, 3, 4, 5, 6] with `size` 3 and `step` 2 gives {ex}. An empty `values` gives []. Raise "
            "ValueError if `size` < 1 or `step` < 1, even when `values` is empty."
        )

    def _spans(self, p):
        if p["anchor"] == "start":
            return "[[i, min(i + size, n)] for i in range(0, n, step)]"
        return "[[max(0, j - size), j] for j in range(n, 0, -step)][::-1]"

    def reference(self, p, spans=None):
        return src(
            """
            def sliding_sums(values, size, step):
                if size < 1 or step < 1:
                    raise ValueError("size and step must be at least 1")
                n = len(values)
                spans = @SPANS@
                out = []
                for lo, hi in spans:
                    if hi - lo < size:
                        @PARTIAL@
                    out.append(sum(values[lo:hi]))
                return out
            """,
            SPANS=spans or self._spans(p),
            PARTIAL="pass" if p["partial"] == "keep" else "continue",
        )

    def variants(self, p):
        cut_start = "j = n" if p["partial"] == "keep" else "break"
        cut_end = "i = 0" if p["partial"] == "keep" else "break"
        if p["anchor"] == "start":
            walk = """
                i = 0
                while i < n:
                    j = i + size
                    if j > n:
                        CUT
                    out.append(prefix[j] - prefix[i])
                    i += step
                """.replace("CUT", cut_start)
        else:
            walk = """
                j = n
                while j > 0:
                    i = j - size
                    if i < 0:
                        CUT
                    out.insert(0, prefix[j] - prefix[i])
                    j -= step
                """.replace("CUT", cut_end)
        return [
            src(
                """
            def sliding_sums(values, size, step):
                if not (size >= 1 and step >= 1):
                    raise ValueError("bad window")
                prefix = [0]
                for v in values:
                    prefix.append(prefix[-1] + v)
                n = len(values)
                out = []
                @WALK@
                return out
            """,
                WALK=walk,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        start = p["anchor"] == "start"
        out = [
            ("partial-rule", self.reference(dict(p, partial="drop" if p["partial"] == "keep" else "keep"))),
            ("anchor", self.reference(dict(p, anchor="end" if start else "start"))),
        ]
        if p["partial"] == "drop":
            spans = (
                "[[i, i + size] for i in range(0, n - size, step)]"
                if start
                else "[[j - size, j] for j in range(n, size, -step)][::-1]"
            )
            out.append(("loses-last-full-window", self.reference(p, spans=spans)))
        else:
            spans = (
                "[[i, min(i + size, n)] for i in range(0, n + 1, step)]"
                if start
                else "[[max(0, j - size), j] for j in range(n, -1, -step)][::-1]"
            )
            out.append(("extra-empty-window", self.reference(p, spans=spans)))
        if not start:
            out.append(("right-to-left", ref.replace("[::-1]", "")))
        out.append(
            (
                "empty-before-check",
                ref.replace(
                    "    if size < 1 or step < 1:",
                    "    if not values:\n        return []\n    if size < 1 or step < 1:",
                ),
            )
        )
        out.append(("no-step-check", ref.replace("if size < 1 or step < 1:", "if size < 1:")))
        return out

    def inputs(self, rng, p, n):
        out = [
            [[], 1, 1],
            [[], 0, 1],
            [[], 2, 0],
            [[1, 2, 3, 4], 2, 1],
            [[1, 2, 3, 4], 2, 2],
            [[1, 2, 3, 4, 5], 2, 2],
            [[1, 2, 3, 4, 5, 6], 3, 2],
            [[1, 2, 3, 4, 5, 6, 7], 3, 2],
            [[1, 2], 3, 1],
            [[5], 1, 1],
            [[1, 2, 3], 1, 3],
            [[1, 2, 3, 4, 5], 2, 3],
            [[1, 2, 3], 0, 1],
            [[1, 2, 3], 2, 0],
            [[1, 2, 3], -1, 1],
            [[1, 2, 3], 1, -1],
            [[1, 2, 3, 4, 5, 6], 3, 3],
            [[4, -1, 2, 0, 3], 4, 1],
            [[1, 2, 3], 3, 1],
            [[1, 2, 3], 5, 2],
        ]
        while len(out) < n:
            values = [rng.randint(-3, 9) for _ in range(rng.randint(0, 9))]
            size = rng.choice([-1, 0, 1, 2, 2, 3, 3, 4, 5])
            step = rng.choice([-1, 0, 1, 1, 2, 2, 3, 4])
            out.append([values, size, step])
        return out

    def valid(self, p, args):
        return arity(args, 3) and is_int_list(args[0]) and is_int(args[1], -100, 100) and is_int(args[2], -100, 100)


class FindPeaks(Family):
    name = "find_peaks"
    entry = "find_peaks"
    aliases = {"find_peaks": ["peak_indices", "local_maxima", "locate_peaks", "peaks_at"]}

    def sample_params(self, rng):
        return {"plateau": rng.choice(["first", "middle", "strict", "loose"]), "edges": rng.random() < 0.5}

    def signature(self, p):
        return "def find_peaks(values: list[int]) -> list[int]"

    def doc(self, p):
        if p["plateau"] == "loose":
            edges = (
                "The first and last indices are compared only with the one neighbour they have, and the only "
                "index of a one-element list is a peak."
                if p["edges"]
                else "The first and last indices are never peaks."
            )
            return (
                "Return the indices of the peaks of `values`, in increasing order, as a list of ints. An index is "
                "a peak if its value is greater than or equal to the value at each neighbouring index (the one "
                "just before it and the one just after it), so equal neighbours do not stop a peak and every "
                f"index of a flat stretch can be one. {edges} An empty `values` gives []."
            )
        edges = (
            "A run at either end of the list needs only be greater than the one neighbouring run it has, and a "
            "run that is the whole list (all values equal) is a peak run."
            if p["edges"]
            else "A run that includes the first or the last element of `values` is never a peak run."
        )
        pick = {
            "first": "Each peak run gives one peak: its first index.",
            "middle": (
                "Each peak run gives one peak: its middle index (first + last) // 2, where first and last "
                "are the run's first and last indices, so a run of even length gives the lower of its two "
                "middle indices."
            ),
            "strict": (
                "A peak run of length 1 gives one peak, its index; a peak run of two or more equal "
                "elements gives none."
            ),
        }[p["plateau"]]
        return (
            "Return the indices of the peaks of `values`, in increasing order, as a list of ints. Split `values` "
            "into runs: maximal stretches of consecutive equal elements (an element with no equal neighbour is a "
            "run of length 1). A run is a peak run if its value is greater than the value of the run just before "
            f"it and greater than the value of the run just after it. {edges} {pick} An empty `values` gives []."
        )

    PICKS = {
        "first": "out.append(lo)",
        "middle": "out.append((lo + hi) // 2)",
        "strict": "if lo == hi:\n    out.append(lo)",
    }

    def reference(self, p, pick=None, edge=None):
        if edge is None:
            edge = "pass" if p["edges"] else "continue"
        if p["plateau"] == "loose":
            return src(
                """
                def find_peaks(values):
                    n = len(values)
                    out = []
                    for i in range(n):
                        if i == 0 or i == n - 1:
                            @EDGE@
                        if i > 0 and values[i - 1] > values[i]:
                            continue
                        if i < n - 1 and values[i + 1] > values[i]:
                            continue
                        out.append(i)
                    return out
                """,
                EDGE=edge,
            )
        return src(
            """
            def find_peaks(values):
                runs = []
                for i, v in enumerate(values):
                    if runs and values[runs[-1][0]] == v:
                        runs[-1][1] = i
                    else:
                        runs.append([i, i])
                out = []
                for k, (lo, hi) in enumerate(runs):
                    v = values[lo]
                    if k == 0 or k == len(runs) - 1:
                        @EDGE@
                    if k > 0 and values[runs[k - 1][0]] >= v:
                        continue
                    if k < len(runs) - 1 and values[runs[k + 1][0]] >= v:
                        continue
                    @PICK@
                return out
            """,
            EDGE=edge,
            PICK=pick or self.PICKS[p["plateau"]],
        )

    def variants(self, p):
        if p["plateau"] == "loose":
            keep = "pass" if p["edges"] else "found = [i for i in found if 0 < i < len(values) - 1]"
            return [
                src(
                    """
                def find_peaks(values):
                    if not values:
                        return []
                    low = min(values) - 1
                    padded = [low] + values + [low]
                    found = [i for i in range(len(values)) if padded[i] <= padded[i + 1] >= padded[i + 2]]
                    @KEEP@
                    return found
                """,
                    KEEP=keep,
                )
            ]
        pick = {
            "first": "out.append(lo)",
            "middle": "out.append(lo + (hi - lo) // 2)",
            "strict": "if hi - lo == 0:\n    out.append(lo)",
        }[p["plateau"]]
        return [
            src(
                """
            from itertools import groupby

            def find_peaks(values):
                runs, pos = [], 0
                for v, grp in groupby(values):
                    size = len(list(grp))
                    runs.append((v, pos, pos + size - 1))
                    pos += size
                out = []
                for k, (v, lo, hi) in enumerate(runs):
                    nbrs = [runs[t][0] for t in (k - 1, k + 1) if 0 <= t < len(runs)]
                    if @EDGE_OK@ and all(v > u for u in nbrs):
                        @PICK@
                return out
            """,
                EDGE_OK="True" if p["edges"] else "len(nbrs) == 2",
                PICK=pick,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        out = [("edge-rule", self.reference(dict(p, edges=not p["edges"])))]
        loose = self.reference(dict(p, plateau="loose"))
        if p["plateau"] == "loose":
            out.append(("strict-comparison", self.reference(dict(p, plateau="strict"))))
            out.append(("strict-on-left", ref.replace("values[i - 1] > values[i]", "values[i - 1] >= values[i]")))
            out.append(
                (
                    "flat-list-no-peaks",
                    ref.replace(
                        "    n = len(values)\n",
                        "    n = len(values)\n    if len(set(values)) == 1:\n        return []\n",
                    ),
                )
            )
            if p["edges"]:
                out.append(("wraps-around", ref.replace("if i > 0 and values[i - 1]", "if values[i - 1]")))
                out.append(("one-element-no-peak", self.reference(p, edge="if n == 1:\n    continue")))
            else:
                out.append(
                    (
                        "trims-ends-first",
                        src("""
                    def find_peaks(values):
                        inner = values[1:-1]
                        n = len(inner)
                        out = []
                        for i in range(n):
                            if i > 0 and inner[i - 1] > inner[i]:
                                continue
                            if i < n - 1 and inner[i + 1] > inner[i]:
                                continue
                            out.append(i + 1)
                        return out
                    """),
                    )
                )
            return out
        if p["plateau"] == "first":
            out.append(("plateau-last", self.reference(p, pick="out.append(hi)")))
            out.append(("shoulders-count", loose.replace("values[i - 1] > values[i]", "values[i - 1] >= values[i]")))
        elif p["plateau"] == "middle":
            out.append(("middle-rounds-up", self.reference(p, pick="out.append((lo + hi + 1) // 2)")))
            out.append(("plateau-first", self.reference(p, pick=self.PICKS["first"])))
        else:
            out.append(("plateaus-count", self.reference(p, pick=self.PICKS["first"])))
            out.append(("non-strict", loose))
        if p["edges"]:
            out.append(
                ("wraps-around", ref.replace("if k > 0 and values[runs[k - 1][0]]", "if values[runs[k - 1][0]]"))
            )
            out.append(("lone-run-no-peak", self.reference(p, edge="if len(runs) == 1:\n    continue")))
        else:
            out.append(
                (
                    "edge-index-only",
                    self.reference(dict(p, edges=True)).replace(
                        "    return out", "    return [i for i in out if 0 < i < len(values) - 1]"
                    ),
                )
            )
        return out

    def inputs(self, rng, p, n):
        out = [
            [[]],
            [[5]],
            [[5, 5]],
            [[1, 3, 2]],
            [[3, 1, 2]],
            [[1, 2, 2, 1]],
            [[1, 2, 2, 2, 1]],
            [[2, 2, 1]],
            [[1, 2, 2]],
            [[1, 2, 2, 3, 1]],
            [[3, 1, 3]],
            [[1, 3, 3, 1, 3, 3, 3, 1]],
            [[0, 1, 0, 1, 0]],
            [[4, 4, 4, 4]],
            [[1, 2]],
            [[2, 1]],
            [[1, 5, 5, 5, 5, 2]],
            [[3, 2, 2, 1, 1, 4]],
        ]
        while len(out) < n:
            values = []
            for _ in range(rng.randint(0, 6)):
                values += [rng.randint(0, 4)] * rng.choice([1, 1, 2, 3])
            out.append([values[:12]])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_int_list(args[0])


class LongestRun(Family):
    name = "longest_run"
    entry = "longest_run"
    aliases = {"longest_run": ["longest_streak", "longest_monotone_run", "max_run", "best_run"]}

    def sample_params(self, rng):
        return {"up": rng.random() < 0.5, "strict": rng.random() < 0.5, "tie": rng.choice(["first", "last"])}

    def signature(self, p):
        return "def longest_run(values: list[int]) -> list[int]"

    def _cmp(self, p):
        return {(True, True): ">", (True, False): ">=", (False, True): "<", (False, False): "<="}[
            (p["up"], p["strict"])
        ]

    def doc(self, p):
        rel = {
            ">": "strictly greater than",
            ">=": "greater than or equal to",
            "<": "strictly less than",
            "<=": "less than or equal to",
        }[self._cmp(p)]
        eq = "so two equal neighbours end a run" if p["strict"] else "so equal neighbours continue a run"
        tie = (
            "the one that starts first (the smallest start)"
            if p["tie"] == "first"
            else "the one that starts last (the largest start)"
        )
        return (
            "A run is a stretch of consecutive elements of `values` in which every element after the first is "
            f"{rel} the element just before it, {eq}; a single element is a run of length 1. Return [start, "
            "length] for the longest run, as a list of two ints: start is the index of its first element and "
            f"length the number of elements in it. If several runs share the greatest length, return {tie}. "
            "An empty `values` gives [0, 0]."
        )

    def reference(self, p):
        return src(
            """
            def longest_run(values):
                best_start, best_len = 0, 0
                start = 0
                for i in range(len(values)):
                    if i > 0 and not values[i] @CMP@ values[i - 1]:
                        start = i
                    length = i - start + 1
                    if length @WIN@ best_len:
                        best_start, best_len = start, length
                return [best_start, best_len]
            """,
            CMP=self._cmp(p),
            WIN=">" if p["tie"] == "first" else ">=",
        )

    def variants(self, p):
        return [
            src(
                """
            def longest_run(values):
                if not values:
                    return [0, 0]
                runs = []
                start = 0
                for i in range(1, len(values) + 1):
                    if i == len(values) or not values[i] @CMP@ values[i - 1]:
                        runs.append([start, i - start])
                        start = i
                best = max(length for _, length in runs)
                tied = [r for r in runs if r[1] == best]
                return tied[@PICK@]
            """,
                CMP=self._cmp(p),
                PICK="0" if p["tie"] == "first" else "-1",
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        return [
            ("strictness", self.reference(dict(p, strict=not p["strict"]))),
            ("tie-rule", self.reference(dict(p, tie="last" if p["tie"] == "first" else "first"))),
            ("direction", self.reference(dict(p, up=not p["up"]))),
            ("counts-steps", ref.replace("length = i - start + 1", "length = i - start")),
            ("empty-minus-one", ref.replace("best_start, best_len = 0, 0", "best_start, best_len = -1, 0")),
        ]

    def inputs(self, rng, p, n):
        out = [
            [[]],
            [[5]],
            [[1, 2, 3]],
            [[3, 2, 1]],
            [[1, 1, 1]],
            [[1, 2, 2, 3]],
            [[3, 3, 2, 1]],
            [[1, 2, 1, 2]],
            [[2, 1, 2, 1]],
            [[1, 3, 2, 4, 6, 5]],
            [[5, 4, 4, 3, 1, 2]],
            [[1, 2, 3, 1, 2, 3]],
            [[0, 0, 1, 1]],
            [[3, 2, 1, 4, 3, 2]],
            [[1, 2, 2, 1, 1, 0]],
        ]
        while len(out) < n:
            hi = rng.choice([2, 5])
            out.append([[rng.randint(0, hi) for _ in range(rng.randint(0, 10))]])
        return out

    def valid(self, p, args):
        return arity(args, 1) and is_int_list(args[0])


class Interleave(Family):
    name = "interleave"
    entry = "interleave"
    aliases = {"interleave": ["round_robin", "weave_lists", "merge_turns", "alternate_merge"]}

    def sample_params(self, rng):
        end = rng.choice(["shortest", "longest"])
        short = rng.choice(["whole", "partial"] if end == "shortest" else ["skip", "fill"])
        return {"end": end, "short": short, "fill": rng.choice([0, -1]) if short == "fill" else 0}

    def signature(self, p):
        return "def interleave(lists: list[list[int]], per_turn: int) -> list[int]"

    def doc(self, p):
        f = p["fill"]
        rule = {
            "skip": (
                "A list with fewer than `per_turn` items left gives what it has, possibly nothing, and a new "
                "round starts as long as some list still has items; so [[1, 2, 3], [4], [5, 6]] with `per_turn` "
                "1 gives [1, 4, 5, 2, 6, 3]."
            ),
            "fill": (
                f"A list with fewer than `per_turn` items left gives what it has followed by {f} for each "
                "missing item, so every turn gives exactly `per_turn` values, and a new round starts as long "
                f"as some list still has items; so [[1, 2, 3], [4], [5, 6]] with `per_turn` 1 gives "
                f"[1, 4, 5, 2, {f}, 6, 3, {f}, {f}]."
            ),
            "whole": (
                "Only whole rounds are taken: stop before the first round in which some list has fewer than "
                "`per_turn` items left; so [[1, 2, 3], [4], [5, 6]] with `per_turn` 1 gives [1, 4, 5]."
            ),
            "partial": (
                "Stop at the first turn of a list that has fewer than `per_turn` items left, taking nothing "
                "from it; everything taken before that turn, including earlier turns of the same round, is "
                "kept; so [[1, 2, 3], [4], [5, 6]] with `per_turn` 1 gives [1, 4, 5, 2]."
            ),
        }[p["short"]]
        return (
            "Merge the lists in `lists` round-robin into one flat list of ints. Work in rounds: in each round "
            "every list takes one turn, in the order the lists appear in `lists` (the first list first), and a "
            f"turn takes the list's next `per_turn` items. Each list's items keep their order. {rule} If `lists` "
            "is empty, return []. Raise ValueError if `per_turn` < 1, even when `lists` is empty."
        )

    def _parts(self, p):
        short = p["short"]
        bounds = (
            "longest = max((len(s) for s in lists), default=0)"
            if p["end"] == "longest"
            else "shortest = min((len(s) for s in lists), default=0)"
        )
        rng = {
            "skip": "range(0, longest, per_turn)",
            "fill": "range(0, longest, per_turn)",
            "whole": "range(0, shortest - per_turn + 1, per_turn)",
            "partial": "range(0, shortest + 1, per_turn)",
        }[short]
        turn = {
            "skip": "out.extend(part)",
            "fill": "out.extend(part + [" + str(p["fill"]) + "] * (per_turn - len(part)))",
            "whole": "out.extend(part)",
            "partial": "if len(part) < per_turn:\n    return out\nout.extend(part)",
        }[short]
        return bounds, rng, turn

    def reference(self, p, rng=None, turn=None):
        bounds, rng0, turn0 = self._parts(p)
        return src(
            """
            def interleave(lists, per_turn):
                if per_turn < 1:
                    raise ValueError("per_turn must be at least 1")
                out = []
                @BOUNDS@
                for pos in @RANGE@:
                    for s in lists:
                        part = s[pos:pos + per_turn]
                        @TURN@
                return out
            """,
            BOUNDS=bounds,
            RANGE=rng or rng0,
            TURN=turn or turn0,
        )

    def _other(self, p, short):
        end = "shortest" if short in ("whole", "partial") else "longest"
        return self.reference(dict(p, end=end, short=short, fill=p["fill"] if short == "fill" else 0))

    def variants(self, p):
        body = {
            "skip": src("""
                from collections import deque
                from itertools import islice

                def interleave(lists, per_turn):
                    if not per_turn >= 1:
                        raise ValueError("bad per_turn")
                    queue = deque(iter(s) for s in lists)
                    out = []
                    while queue:
                        it = queue.popleft()
                        part = list(islice(it, per_turn))
                        out.extend(part)
                        if len(part) == per_turn:
                            queue.append(it)
                    return out
                """),
            "fill": src(
                """
                def interleave(lists, per_turn):
                    if not per_turn >= 1:
                        raise ValueError("bad per_turn")
                    rounds = -(-max((len(s) for s in lists), default=0) // per_turn)
                    padded = [s + [@F@] * (rounds * per_turn - len(s)) for s in lists]
                    return [s[r * per_turn + k] for r in range(rounds) for s in padded for k in range(per_turn)]
                """,
                F=str(p["fill"]),
            ),
            "whole": src("""
                def interleave(lists, per_turn):
                    if not per_turn >= 1:
                        raise ValueError("bad per_turn")
                    if not lists:
                        return []
                    rounds = min(len(s) for s in lists) // per_turn
                    return [s[r * per_turn + k] for r in range(rounds) for s in lists for k in range(per_turn)]
                """),
            "partial": src("""
                from itertools import islice

                def interleave(lists, per_turn):
                    if not per_turn >= 1:
                        raise ValueError("bad per_turn")
                    its = [iter(s) for s in lists]
                    out = []
                    while its:
                        for it in its:
                            part = list(islice(it, per_turn))
                            if len(part) < per_turn:
                                return out
                            out.extend(part)
                    return out
                """),
        }
        return [body[p["short"]]]

    def misreadings(self, p):
        short = p["short"]
        ref = self.reference(p)
        out = []
        if short == "whole":
            out.append(("keeps-partial-round", self._other(p, "partial")))
            out.append(("runs-to-longest", self._other(p, "skip")))
            out.append(("drops-last-round", self.reference(p, rng="range(0, shortest - per_turn, per_turn)")))
            out.append(("takes-partial-blocks", self.reference(p, rng="range(0, shortest, per_turn)")))
        elif short == "partial":
            out.append(("whole-rounds-only", self._other(p, "whole")))
            out.append(("runs-to-longest", self._other(p, "skip")))
            out.append(
                (
                    "finishes-round",
                    src("""
                def interleave(lists, per_turn):
                    if per_turn < 1:
                        raise ValueError("per_turn must be at least 1")
                    out = []
                    shortest = min((len(s) for s in lists), default=0)
                    for pos in range(0, shortest + 1, per_turn):
                        ran_out = False
                        for s in lists:
                            part = s[pos:pos + per_turn]
                            if len(part) < per_turn:
                                ran_out = True
                                continue
                            out.extend(part)
                        if ran_out:
                            return out
                    return out
                """),
                )
            )
            out.append(
                (
                    "takes-partial-turn",
                    self.reference(
                        p, turn="if len(part) < per_turn:\n    out.extend(part)\n    return out\nout.extend(part)"
                    ),
                )
            )
        elif short == "skip":
            out.append(("stops-at-shortest", self._other(p, "whole")))
            out.append(
                (
                    "tails-appended",
                    src("""
                def interleave(lists, per_turn):
                    if per_turn < 1:
                        raise ValueError("per_turn must be at least 1")
                    rounds = min((len(s) for s in lists), default=0) // per_turn
                    out = [s[r * per_turn + k] for r in range(rounds) for s in lists for k in range(per_turn)]
                    for s in lists:
                        out.extend(s[rounds * per_turn:])
                    return out
                """),
                )
            )
            out.append(
                ("drops-partial-turns", self.reference(p, turn="if len(part) == per_turn:\n    out.extend(part)"))
            )
        else:
            f = str(p["fill"])
            out.append(("no-fill", self._other(p, "skip")))
            out.append(
                (
                    "fill-at-end",
                    src(
                        """
                def interleave(lists, per_turn):
                    if per_turn < 1:
                        raise ValueError("per_turn must be at least 1")
                    longest = max((len(s) for s in lists), default=0)
                    rounds = -(-longest // per_turn)
                    out = []
                    for pos in range(0, longest, per_turn):
                        for s in lists:
                            out.extend(s[pos:pos + per_turn])
                    return out + [@F@] * (rounds * per_turn * len(lists) - len(out))
                """,
                        F=f,
                    ),
                )
            )
            out.append(
                ("fills-empty-turns-only", self.reference(p, turn=f"out.extend(part if part else [{f}] * per_turn)"))
            )
        out.append(
            (
                "no-per-turn-check",
                ref.replace('    if per_turn < 1:\n        raise ValueError("per_turn must be at least 1")\n', ""),
            )
        )
        return out

    def inputs(self, rng, p, n):
        out = []
        for lists in [
            [],
            [[]],
            [[], []],
            [[1, 2, 3]],
            [[1, 2], [3, 4]],
            [[1, 2, 3], [4]],
            [[1], [2, 3, 4]],
            [[1, 2, 3], [4], [5, 6]],
            [[1, 2, 3, 4], [5, 6, 7, 8]],
            [[1, 2, 3, 4, 5], [6, 7]],
            [[], [1, 2]],
            [[1, 2], []],
            [[1], [2], [3]],
            [[1, 2, 3], [4, 5, 6, 7], [8]],
            [[1, 2, 3, 4, 5], [6, 7, 8]],
            [[1, 2, 3], [4, 5, 6]],
            [[1, 2, 3, 4], [5, 6], [7, 8, 9]],
        ]:
            out += [[lists, 1], [lists, 2]]
        out += [
            [[[1, 2, 3], [4, 5]], 3],
            [[[1, 2], [3]], 0],
            [[[1, 2], [3]], -1],
            [[], 0],
            [[[1, 2, 3, 4, 5, 6], [7, 8, 9]], 3],
        ]
        while len(out) < n:
            lists, nxt = [], 1
            for _ in range(rng.randint(0, 4)):
                m = rng.randint(0, 5)
                if rng.random() < 0.8:
                    lists.append(list(range(nxt, nxt + m)))
                    nxt += m
                else:
                    lists.append([rng.randint(-1, 3) for _ in range(m)])
            out.append([lists, rng.choice([-1, 0, 1, 1, 2, 2, 2, 3])])
        return out

    def valid(self, p, args):
        return (
            arity(args, 2)
            and isinstance(args[0], list)
            and len(args[0]) <= 10
            and all(is_int_list(s, max_len=20) for s in args[0])
            and is_int(args[1], -100, 100)
        )


class FlattenDepth(Family):
    name = "flatten_depth"
    entry = "flatten_depth"
    aliases = {"flatten_depth": ["flatten_levels", "flatten_to", "unnest", "flat_depth"]}

    MAX_LEVEL = 6
    MAX_NODES = 40

    def sample_params(self, rng):
        return {"levels": rng.choice(["top", "below"]), "empties": rng.choice(["keep", "drop"])}

    def signature(self, p):
        return "def flatten_depth(nested: list, depth: int) -> list"

    def doc(self, p):
        levels = (
            "Splice every list at levels 1 to `depth`; lists at deeper levels stay lists. So `depth` 0 splices "
            "nothing, and [1, [2, [3, [4]]]] with `depth` 1 gives [1, 2, [3, [4]]]."
            if p["levels"] == "top"
            else "Keep every list at levels 1 to `depth` as a list, and splice every list at a deeper level. So "
            "`depth` 0 gives a flat list of all the ints, and [1, [2, [3, [4]]]] with `depth` 1 gives "
            "[1, [2, 3, 4]]."
        )
        empties = (
            "A spliced empty list contributes nothing, but a list that is not spliced stays, even if it is "
            "empty or holds only empty lists."
            if p["empties"] == "keep"
            else "After splicing, leave out every list in the result, other than the result itself, that holds no "
            "int anywhere inside it, such as [] or [[], []]."
        )
        return (
            "`nested` is a list whose elements are ints or lists of the same kind, with lists at most 6 levels "
            "below the outer list and at most 40 ints and lists in all, not counting the outer list. Levels are "
            "counted in `nested` as given: the outer list is at level 0, a list directly inside it at level 1, a "
            "list inside that at level 2, and so on. To splice a list is to "
            f"replace it, where it stands, by its own elements. {levels} {empties} The ints keep their order. "
            "Return the result as a new list. Raise ValueError if `depth` < 0."
        )

    def reference(self, p, splice=None):
        if splice is None:
            splice = "level + 1 <= depth" if p["levels"] == "top" else "level + 1 > depth"
        keep = "out.append(inner)" if p["empties"] == "keep" else "if inner:\n    out.append(inner)"
        return src(
            """
            def flatten_depth(nested, depth):
                if depth < 0:
                    raise ValueError("depth must not be negative")

                def walk(items, level):
                    out = []
                    for x in items:
                        if not isinstance(x, list):
                            out.append(x)
                        elif @SPLICE@:
                            out.extend(walk(x, level + 1))
                        else:
                            inner = walk(x, level + 1)
                            @KEEP@
                    return out

                return walk(nested, 0)
            """,
            SPLICE=splice,
            KEEP=keep,
        )

    def variants(self, p):
        finish = (
            "return result"
            if p["empties"] == "keep"
            else """
            def prune(x):
                kept = []
                for y in x:
                    if isinstance(y, list):
                        y = prune(y)
                        if not y:
                            continue
                    kept.append(y)
                return kept

            return prune(result)
            """
        )
        if p["levels"] == "top":
            body = """
                result = list(nested)
                for _ in range(depth):
                    if not any(isinstance(x, list) for x in result):
                        break
                    spliced = []
                    for x in result:
                        if isinstance(x, list):
                            spliced.extend(x)
                        else:
                            spliced.append(x)
                    result = spliced
                """
        else:
            body = """
                def ints(x):
                    found, stack = [], [iter(x)]
                    while stack:
                        for y in stack[-1]:
                            if isinstance(y, list):
                                stack.append(iter(y))
                                break
                            found.append(y)
                        else:
                            stack.pop()
                    return found

                def shape(x, d):
                    if d == 0:
                        return ints(x)
                    return [shape(y, d - 1) if isinstance(y, list) else y for y in x]

                result = shape(nested, depth)
                """
        return [
            src(
                """
            def flatten_depth(nested, depth):
                if not depth >= 0:
                    raise ValueError("negative depth")
                @BODY@
                @FINISH@
            """,
                BODY=body,
                FINISH=finish,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        top = p["levels"] == "top"
        out = [
            ("levels-rule", self.reference(dict(p, levels="below" if top else "top"))),
            ("empties-rule", self.reference(dict(p, empties="drop" if p["empties"] == "keep" else "keep"))),
            ("depth-off-by-one", self.reference(p, splice="level + 1 < depth" if top else "level + 1 >= depth")),
            (
                "zero-means-all" if top else "zero-means-none",
                self.reference(p, splice="level + 1 <= depth or depth == 0" if top else "depth and level + 1 > depth"),
            ),
            (
                "no-negative-check",
                ref.replace('    if depth < 0:\n        raise ValueError("depth must not be negative")\n', ""),
            ),
        ]
        if p["empties"] == "drop":
            out.append(("drops-only-empty-input", ref.replace("if inner:", "if x:")))
        return out

    def _random(self, rng, level):
        items = []
        for _ in range(rng.randint(0, 3 if level else 4)):
            if level < 3 and rng.random() < 0.4:
                items.append(self._random(rng, level + 1))
            else:
                items.append(rng.randint(0, 9))
        return items

    def inputs(self, rng, p, n):
        deep = [1, [2, [3, [4]]]]
        empty = [[], [[]], 1]
        out = [
            [[], 0],
            [[], 2],
            [[1, 2], 0],
            [[1, 2], 1],
            [deep, 0],
            [deep, 1],
            [deep, 2],
            [deep, 3],
            [empty, 0],
            [empty, 1],
            [empty, 2],
            [[1, [2, 3], [[4], []]], 1],
            [[[[[]]]], 1],
            [[[1], [], [[2, []]]], 2],
            [[1, 2], -1],
            [[[1]], -2],
            [[[[1, 2]], 3], 1],
            [[[], [5, []]], 0],
        ]
        while len(out) < n:
            out.append([self._random(rng, 0), rng.randint(-1, 4)])
        return out

    def valid(self, p, args):
        if not arity(args, 2) or not is_int(args[1], -100, 100) or not isinstance(args[0], list):
            return False
        nodes, stack = 0, [(args[0], 0)]
        while stack:
            x, level = stack.pop()
            if level > self.MAX_LEVEL:
                return False
            for y in x:
                nodes += 1
                if nodes > self.MAX_NODES:
                    return False
                if isinstance(y, list):
                    stack.append((y, level + 1))
                elif not is_int(y):
                    return False
        return True


class GroupRuns(Family):
    name = "group_runs"
    entry = "group_runs"
    aliases = {"group_runs": ["group_consecutive", "split_runs", "segment_runs", "run_groups"]}

    KEYS = {"equal": "x", "parity": "x % 2", "sign": "(x > 0) - (x < 0)", "nonneg": "x >= 0"}

    def sample_params(self, rng):
        return {
            "key": rng.choice(["equal", "parity", "sign", "nonneg"]),
            "short": rng.choice(["drop", "pool", "absorb"]),
            "lengths": rng.random() < 0.5,
        }

    def signature(self, p):
        out = "list[int]" if p["lengths"] else "list[list[int]]"
        return f"def group_runs(values: list[int], min_size: int) -> {out}"

    def doc(self, p):
        key = {
            "equal": "x itself, so a run is a stretch of equal values",
            "parity": "whether x is even or odd (for negative numbers too: -3 is odd, and -2 and 0 are even)",
            "sign": (
                "its sign, with three possible keys: negative, zero and positive, so 0 is never in the same "
                "run as a nonzero value"
            ),
            "nonneg": "whether x < 0 or x >= 0, so 0 shares a run with positive values",
        }[p["key"]]
        short = {
            "drop": "Every long run is a group, and short runs are left out.",
            "pool": (
                "Every long run is a group. Each maximal stretch of consecutive short runs is combined into "
                "one group, whatever its size, so a short run between two long runs is a group on its own."
            ),
            "absorb": (
                "Every long run starts a group. Each short run is added to the end of the group of the "
                "nearest long run before it; short runs that come before the first long run are added, in "
                "order, to the front of the first long run's group instead. If no run is long, all of "
                "`values` forms one group."
            ),
        }[p["short"]]
        ret = (
            "the list of group sizes (the number of elements in each group)"
            if p["lengths"]
            else "the list of groups, each a list of its elements in their original order"
        )
        return (
            "Split `values` into runs: maximal stretches of consecutive elements that have the same key, where "
            f"the key of an element x is {key}. A run is short if it has fewer than `min_size` elements and long "
            f"otherwise. {short} Return {ret}, with groups in the order they occur in `values`. An empty `values` "
            "gives []. Raise ValueError if `min_size` < 1."
        )

    SHORT = {
        "drop": "groups = [r for r in runs if len(r) >= min_size]",
        "pool": """
            groups = []
            pooling = False
            for r in runs:
                if len(r) >= min_size:
                    groups.append(r)
                    pooling = False
                elif pooling:
                    groups[-1].extend(r)
                else:
                    groups.append(r)
                    pooling = True
            """,
        "absorb": """
            groups = []
            lead = []
            for r in runs:
                if len(r) >= min_size:
                    groups.append(lead + r)
                    lead = []
                elif groups:
                    groups[-1].extend(r)
                else:
                    lead.extend(r)
            if lead:
                groups.append(lead)
            """,
    }

    def reference(self, p, short=None):
        return src(
            """
            def group_runs(values, min_size):
                if min_size < 1:
                    raise ValueError("min_size must be at least 1")

                def key(x):
                    return @KEY@

                runs = []
                for x in values:
                    if runs and key(runs[-1][-1]) == key(x):
                        runs[-1].append(x)
                    else:
                        runs.append([x])
                @SHORT@
                return @OUT@
            """,
            KEY=self.KEYS[p["key"]],
            SHORT=short or self.SHORT[p["short"]],
            OUT="[len(g) for g in groups]" if p["lengths"] else "groups",
        )

    def variants(self, p):
        key = {"equal": "x", "parity": "x & 1", "sign": "0 if x == 0 else (1 if x > 0 else -1)", "nonneg": "x < 0"}[
            p["key"]
        ]
        short = {
            "drop": "groups = [r for r in runs if len(r) >= min_size]",
            "pool": """
                groups = []
                for is_short, block in groupby(runs, key=lambda r: len(r) < min_size):
                    block = list(block)
                    if is_short:
                        groups.append([x for r in block for x in r])
                    else:
                        groups.extend(block)
                """,
            "absorb": """
                longs = [i for i, r in enumerate(runs) if len(r) >= min_size]
                if not longs:
                    groups = [[x for r in runs for x in r]] if runs else []
                else:
                    owner = [max([j for j in longs if j <= i], default=longs[0]) for i in range(len(runs))]
                    groups = [[x for i, r in enumerate(runs) if owner[i] == j for x in r] for j in longs]
                """,
        }[p["short"]]
        out = "list(map(len, groups))" if p["lengths"] else "groups"
        return [
            src(
                """
            from itertools import groupby

            def group_runs(values, min_size):
                if not min_size >= 1:
                    raise ValueError("bad min_size")
                runs = [list(g) for _, g in groupby(values, key=lambda x: @KEY@)]
                @SHORT@
                return @OUT@
            """,
                KEY=key,
                SHORT=short,
                OUT=out,
            )
        ]

    def misreadings(self, p):
        ref = self.reference(p)
        siblings = {"drop": ["pool", "absorb"], "pool": ["drop"], "absorb": ["drop"]}[p["short"]]
        out = [("short-rule-" + s, self.reference(dict(p, short=s))) for s in siblings]
        out.append(("at-most-is-short", ref.replace("len(r) >= min_size", "len(r) > min_size")))
        if p["short"] == "pool":
            out.append(
                (
                    "pool-needs-min-size",
                    self.reference(
                        p,
                        short=textwrap.dedent(self.SHORT["pool"]).strip("\n")
                        + "\ngroups = [g for g in groups if len(g) >= min_size]",
                    ),
                )
            )
        elif p["short"] == "absorb":
            out.append(("leading-dropped", ref.replace("lead.extend(r)", "pass")))
            out.append(
                (
                    "absorbed-by-next",
                    self.reference(
                        p,
                        short="""
                groups = []
                lead = []
                for r in runs:
                    if len(r) >= min_size:
                        groups.append(lead + r)
                        lead = []
                    else:
                        lead.extend(r)
                if lead:
                    if groups:
                        groups[-1].extend(lead)
                    else:
                        groups.append(lead)
                """,
                    ),
                )
            )
        if p["key"] in ("sign", "nonneg"):
            out.append(("zero-rule", self.reference(dict(p, key="nonneg" if p["key"] == "sign" else "sign"))))
        else:
            out.append(
                (
                    "not-consecutive",
                    ref.replace(
                        "if runs and key(runs[-1][-1]) == key(x):\n            runs[-1].append(x)",
                        "if any(key(r[-1]) == key(x) for r in runs):\n"
                        "            next(r for r in runs if key(r[-1]) == key(x)).append(x)",
                    ),
                )
            )
        out.append(
            (
                "no-check",
                ref.replace('    if min_size < 1:\n        raise ValueError("min_size must be at least 1")\n', ""),
            )
        )
        return out

    def inputs(self, rng, p, n):
        out = [
            [[], 1],
            [[], 0],
            [[5], 1],
            [[5], 2],
            [[1, 1, 2], 2],
            [[1, 1, 2, 2, 2, 3], 2],
            [[1, 2, 3], 2],
            [[1, 1, 1], 0],
            [[1, 1, 1], -1],
            [[2, 4, 1, 3, 5, 6], 2],
            [[-1, 0, 1, 0, -2], 2],
            [[0, 0, -1, 2, 2], 2],
            [[1, 2, 2, 3, 3, 3, 4], 3],
            [[7, 7, 1, 7, 7], 2],
            [[5, 5, 1, 2, 3, 3, 4], 2],
            [[1, 2, 3, 3], 2],
            [[-2, -2, 0, 3, 3, 0], 2],
        ]
        while len(out) < n:
            values = []
            for _ in range(rng.randint(0, 6)):
                values += [rng.randint(-3, 3)] * rng.choice([1, 1, 2, 3])
            out.append([values[:12], rng.choice([-1, 0, 1, 2, 2, 2, 3, 3, 4])])
        return out

    def valid(self, p, args):
        return arity(args, 2) and is_int_list(args[0]) and is_int(args[1], -100, 100)
