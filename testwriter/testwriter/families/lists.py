"""Families over lists of integers: selection, chunking, interval merging, bucketing."""

from __future__ import annotations

from ..core import Family, arity, is_int, is_int_list, src


class KthValue(Family):
    name = "kth_value"
    entry = "kth_value"
    aliases = {"kth_value": ["nth_value", "kth_element", "select_kth", "rank_value"]}

    def sample_params(self, rng):
        return {
            "order": rng.choice(["largest", "smallest"]),
            "distinct": rng.random() < 0.6,
            "missing": rng.choice(["None", "-1", "0"]),
        }

    def signature(self, p):
        return "def kth_value(values: list[int], k: int) -> int | None"

    def doc(self, p):
        dup = (
            "Equal values count once."
            if p["distinct"]
            else "Equal values count separately, so [5, 5, 3] has 5 as both its first and second largest."
        )
        if not p["distinct"] and p["order"] == "smallest":
            dup = "Equal values count separately, so [3, 3, 5] has 3 as both its first and second smallest."
        return (
            f"Return the k-th {p['order']} value in `values`, counting k from 1. {dup} "
            f"If there are fewer than k such values, return {p['missing']}. Raise ValueError if k < 1."
        )

    def _pool(self, p):
        base = "set(values)" if p["distinct"] else "values"
        rev = "True" if p["order"] == "largest" else "False"
        return base, rev

    def reference(self, p):
        base, rev = self._pool(p)
        return src(
            """
            def kth_value(values, k):
                if k < 1:
                    raise ValueError("k must be at least 1")
                pool = sorted(@BASE@, reverse=@REV@)
                if len(pool) < k:
                    return @MISSING@
                return pool[k - 1]
            """,
            BASE=base,
            REV=rev,
            MISSING=p["missing"],
        )

    def variants(self, p):
        base, _ = self._pool(p)
        pick = "heapq.nlargest" if p["order"] == "largest" else "heapq.nsmallest"
        loop_cmp = ">" if p["order"] == "largest" else "<"
        v1 = src(
            """
            import heapq

            def kth_value(values, k):
                if k < 1:
                    raise ValueError("bad k")
                pool = list(@BASE@)
                if k > len(pool):
                    return @MISSING@
                return @PICK@(k, pool)[-1]
            """,
            BASE=base,
            PICK=pick,
            MISSING=p["missing"],
        )
        v2 = src(
            """
            def kth_value(values, k):
                if not k >= 1:
                    raise ValueError("bad k")
                remaining = list(@BASE@)
                found = None
                for _ in range(k):
                    if not remaining:
                        return @MISSING@
                    best = remaining[0]
                    for v in remaining:
                        if v @CMP@ best:
                            best = v
                    remaining.remove(best)
                    found = best
                return found
            """,
            BASE=base,
            CMP=loop_cmp,
            MISSING=p["missing"],
        )
        return [v1, v2]

    def misreadings(self, p):
        base, rev = self._pool(p)
        other = "values" if p["distinct"] else "set(values)"
        flip = "False" if rev == "True" else "True"
        tmpl = """
            def kth_value(values, k):
                if k < 1:
                    raise ValueError("k must be at least 1")
                pool = sorted(@BASE@, reverse=@REV@)
                if len(pool) < k:
                    return @MISSING@
                return pool[@IDX@]
            """
        out = [
            ("duplicates-rule", src(tmpl, BASE=other, REV=rev, MISSING=p["missing"], IDX="k - 1")),
            ("wrong-order", src(tmpl, BASE=base, REV=flip, MISSING=p["missing"], IDX="k - 1")),
            (
                "zero-based-k",
                src(
                    """
                def kth_value(values, k):
                    if k < 0:
                        raise ValueError("bad k")
                    pool = sorted(@BASE@, reverse=@REV@)
                    if len(pool) <= k:
                        return @MISSING@
                    return pool[k]
                """,
                    BASE=base,
                    REV=rev,
                    MISSING=p["missing"],
                ),
            ),
            (
                "no-k-check",
                src(
                    """
                def kth_value(values, k):
                    pool = sorted(@BASE@, reverse=@REV@)
                    if len(pool) < k or k < 1:
                        return @MISSING@
                    return pool[k - 1]
                """,
                    BASE=base,
                    REV=rev,
                    MISSING=p["missing"],
                ),
            ),
            (
                "clamp-to-last",
                src(
                    """
                def kth_value(values, k):
                    if k < 1:
                        raise ValueError("bad k")
                    pool = sorted(@BASE@, reverse=@REV@)
                    if not pool:
                        return @MISSING@
                    return pool[min(k, len(pool)) - 1]
                """,
                    BASE=base,
                    REV=rev,
                    MISSING=p["missing"],
                ),
            ),
        ]
        return out

    def inputs(self, rng, p, n):
        out = [
            [[], 1],
            [[], 0],
            [[4], 1],
            [[4], 2],
            [[2, 2, 2], 1],
            [[2, 2, 2], 2],
            [[2, 2, 2], 3],
            [[5, 5, 3], 2],
            [[3, 3, 5], 2],
            [[1, 2, 3], 0],
            [[1, 2, 3], -1],
            [[1, 2, 3], 3],
            [[1, 2, 3], 4],
        ]
        while len(out) < n:
            values = [rng.randint(-4, 4) for _ in range(rng.randint(0, 7))]
            out.append([values, rng.randint(-1, len(values) + 2)])
        return out

    def domain(self, p):
        return "`values` is a list of at most 40 integers, each from -1000000 to 1000000, and `k` is an integer from -100 to 100."

    def valid(self, p, args):
        return arity(args, 2) and is_int_list(args[0]) and is_int(args[1], -100, 100)


class Chunk(Family):
    name = "chunk"
    entry = "chunk"
    aliases = {"chunk": ["chunked", "split_chunks", "batch_items", "group_into"]}

    def sample_params(self, rng):
        mode = rng.choice(["keep", "drop", "pad"])
        return {"mode": mode, "pad": rng.choice(["0", "None"]) if mode == "pad" else ""}

    def signature(self, p):
        return "def chunk(items: list[int], size: int) -> list[list[int | None]]"

    def doc(self, p):
        tail = {
            "keep": "If the last chunk is shorter than size, keep it as it is.",
            "drop": "If the last chunk is shorter than size, leave it out.",
            "pad": f"If the last chunk is shorter than size, pad it at the end with {p['pad']} up to length size.",
        }
        return (
            "Split `items` into consecutive chunks of length `size`, keeping their order, and return the "
            f"list of chunks. {tail[p['mode']]} An empty `items` gives []. Raise ValueError if size < 1."
        )

    def _tail(self, p):
        return {
            "keep": "pass",
            "drop": "out.pop()",
            "pad": "out[-1] = out[-1] + [" + p["pad"] + "] * (size - len(out[-1]))",
        }[p["mode"]]

    def reference(self, p):
        return src(
            """
            def chunk(items, size):
                if size < 1:
                    raise ValueError("size must be at least 1")
                out = [items[i:i + size] for i in range(0, len(items), size)]
                if out and len(out[-1]) < size:
                    @TAIL@
                return out
            """,
            TAIL=self._tail(p),
        )

    def variants(self, p):
        finish = {
            "keep": "if current:\n    out.append(current)",
            "drop": "pass",
            "pad": "if current:\n    out.append(current + [" + p["pad"] + "] * (size - len(current)))",
        }
        return [
            src(
                """
            def chunk(items, size):
                if not size >= 1:
                    raise ValueError("bad size")
                out, current = [], []
                for x in items:
                    current.append(x)
                    if len(current) == size:
                        out.append(current)
                        current = []
                @FINISH@
                return out
            """,
                FINISH=finish[p["mode"]],
            )
        ]

    def misreadings(self, p):
        other = {"keep": "drop", "drop": "keep", "pad": "keep"}[p["mode"]]
        alt = dict(p, mode=other)
        return [
            ("wrong-tail-rule", self.reference(alt)),
            (
                "size-zero-empty",
                src(
                    """
                def chunk(items, size):
                    if size < 1:
                        return []
                    out = [items[i:i + size] for i in range(0, len(items), size)]
                    if out and len(out[-1]) < size:
                        @TAIL@
                    return out
                """,
                    TAIL=self._tail(p),
                ),
            ),
            (
                "full-chunks-only",
                src(
                    """
                def chunk(items, size):
                    if size < 1:
                        raise ValueError("bad size")
                    out = [items[i:i + size] for i in range(0, len(items) - size + 1, size)]
                    if out and len(out[-1]) < size:
                        @TAIL@
                    return out
                """,
                    TAIL=self._tail(p),
                ),
            ),
        ]

    def inputs(self, rng, p, n):
        out = [
            [[], 1],
            [[], 3],
            [[1], 1],
            [[1], 2],
            [[1, 2, 3], 0],
            [[1, 2, 3], -2],
            [[1, 2, 3], 3],
            [[1, 2, 3, 4], 3],
            [[1, 2, 3, 4, 5], 2],
            [[1, 2], 5],
            [[0, 0, 0], 2],
        ]
        while len(out) < n:
            items = [rng.randint(-3, 9) for _ in range(rng.randint(0, 9))]
            out.append([items, rng.randint(-1, 6)])
        return out

    def domain(self, p):
        return "`items` is a list of at most 40 integers, each from -1000000 to 1000000, and `size` is an integer from -100 to 100."

    def valid(self, p, args):
        return arity(args, 2) and is_int_list(args[0]) and is_int(args[1], -100, 100)


class MergeIntervals(Family):
    name = "merge_intervals"
    entry = "merge"
    aliases = {"merge": ["merge_intervals", "union_intervals", "coalesce_ranges"]}

    def sample_params(self, rng):
        return {"closed": rng.random() < 0.5}

    def signature(self, p):
        return "def merge(intervals: list[list[int]]) -> list[list[int]]"

    def doc(self, p):
        if p["closed"]:
            rule = (
                "Each interval [start, end] includes both ends. Intervals that share at least one point are "
                "merged, so [1, 3] and [3, 5] become [1, 5]. An interval with start == end is a single point."
            )
        else:
            rule = (
                "Each interval [start, end] covers start up to but not including end. Intervals are merged only "
                "if they overlap, so [1, 3] and [3, 5] stay separate. An interval with start == end is empty and "
                "is left out."
            )
        return (
            f"Merge the intervals in `intervals` and return the result sorted by start. {rule} "
            "Raise ValueError if any interval has start > end. The input list is not modified."
        )

    def reference(self, p):
        keep = "" if p["closed"] else "if s < e"
        join = "<=" if p["closed"] else "<"
        return src(
            """
            def merge(intervals):
                for s, e in intervals:
                    if s > e:
                        raise ValueError("start after end")
                out = []
                for s, e in sorted([s, e] for s, e in intervals @KEEP@):
                    if out and s @JOIN@ out[-1][1]:
                        out[-1][1] = max(out[-1][1], e)
                    else:
                        out.append([s, e])
                return out
            """,
            KEEP=keep,
            JOIN=join,
        )

    def variants(self, p):
        keep = "" if p["closed"] else "if a < b"
        gap = ">" if p["closed"] else ">="
        return [
            src(
                """
            def merge(intervals):
                if any(a > b for a, b in intervals):
                    raise ValueError("bad interval")
                spans = sorted((a, b) for a, b in intervals @KEEP@)
                result = []
                i = 0
                while i < len(spans):
                    lo, hi = spans[i]
                    j = i + 1
                    while j < len(spans) and not spans[j][0] @GAP@ hi:
                        hi = max(hi, spans[j][1])
                        j += 1
                    result.append([lo, hi])
                    i = j
                return result
            """,
                KEEP=keep,
                GAP=gap,
            )
        ]

    def misreadings(self, p):
        other = self.reference(dict(p, closed=not p["closed"]))
        keep = "" if p["closed"] else "if s < e"
        join = "<=" if p["closed"] else "<"
        return [
            ("touching-rule", other),
            (
                "no-max",
                src(
                    """
                def merge(intervals):
                    for s, e in intervals:
                        if s > e:
                            raise ValueError("start after end")
                    out = []
                    for s, e in sorted([s, e] for s, e in intervals @KEEP@):
                        if out and s @JOIN@ out[-1][1]:
                            out[-1][1] = e
                        else:
                            out.append([s, e])
                    return out
                """,
                    KEEP=keep,
                    JOIN=join,
                ),
            ),
            (
                "unsorted",
                src(
                    """
                def merge(intervals):
                    for s, e in intervals:
                        if s > e:
                            raise ValueError("start after end")
                    out = []
                    for s, e in [[s, e] for s, e in intervals @KEEP@]:
                        if out and s @JOIN@ out[-1][1] and s >= out[-1][0]:
                            out[-1][1] = max(out[-1][1], e)
                        else:
                            out.append([s, e])
                    return out
                """,
                    KEEP=keep,
                    JOIN=join,
                ),
            ),
            (
                "no-validation",
                src(
                    """
                def merge(intervals):
                    out = []
                    for s, e in sorted([min(s, e), max(s, e)] for s, e in intervals):
                        if @DROP@ False:
                            continue
                        if out and s @JOIN@ out[-1][1]:
                            out[-1][1] = max(out[-1][1], e)
                        else:
                            out.append([s, e])
                    return out
                """,
                    DROP="" if p["closed"] else "s == e or",
                    JOIN=join,
                ),
            ),
        ]

    def inputs(self, rng, p, n):
        out = [
            [[]],
            [[[1, 3], [3, 5]]],
            [[[3, 5], [1, 3]]],
            [[[1, 1]]],
            [[[2, 2], [1, 3]]],
            [[[1, 5], [2, 3]]],
            [[[5, 1]]],
            [[[1, 2], [4, 6], [2, 4]]],
            [[[0, 0], [0, 0]]],
            [[[1, 4], [0, 1], [6, 6]]],
        ]
        while len(out) < n:
            k = rng.randint(0, 5)
            ivs = []
            for _ in range(k):
                a = rng.randint(0, 9)
                ivs.append([a, a + rng.randint(-1 if rng.random() < 0.08 else 0, 4)])
            out.append([ivs])
        return out

    def domain(self, p):
        return "`intervals` is a list of at most 30 intervals, each a list of two integers from -1000000 to 1000000."

    def valid(self, p, args):
        if not arity(args, 1) or not isinstance(args[0], list) or len(args[0]) > 30:
            return False
        return all(isinstance(iv, list) and len(iv) == 2 and is_int(iv[0]) and is_int(iv[1]) for iv in args[0])


class Bucket(Family):
    name = "bucket"
    entry = "bucket"
    aliases = {"bucket": ["bucket_index", "find_bucket", "bin_of"]}

    def sample_params(self, rng):
        return {"closed": rng.choice(["lower", "upper"]), "outside": rng.choice(["minus_one", "clip"])}

    def signature(self, p):
        return "def bucket(x: int, edges: list[int]) -> int"

    def doc(self, p):
        cover = (
            "Bucket i covers edges[i] <= x < edges[i + 1]: it includes its lower edge and excludes its upper one."
            if p["closed"] == "lower"
            else "Bucket i covers edges[i] < x <= edges[i + 1]: it excludes its lower edge and includes its upper one."
        )
        outside = (
            "If x is in no bucket, return -1."
            if p["outside"] == "minus_one"
            else "If x is in no bucket, return 0 when x is smaller than every value the buckets cover, and the "
            "index of the last bucket when x is larger than every value they cover."
        )
        return (
            "`edges` is a strictly increasing list of n + 1 integers defining n buckets, numbered from 0. "
            f"{cover} Return the index of the bucket that contains x. {outside} Raise ValueError if `edges` "
            "has fewer than 2 values or is not strictly increasing."
        )

    def reference(self, p):
        if p["closed"] == "lower":
            find, low_side = "bisect.bisect_right(edges, x) - 1", "x < edges[0]"
        else:
            find, low_side = "bisect.bisect_left(edges, x) - 1", "x <= edges[0]"
        miss = "return -1" if p["outside"] == "minus_one" else f"return 0 if {low_side} else len(edges) - 2"
        return src(
            """
            import bisect

            def bucket(x, edges):
                if len(edges) < 2 or any(a >= b for a, b in zip(edges, edges[1:])):
                    raise ValueError("edges must be strictly increasing")
                i = @FIND@
                if i < 0 or i >= len(edges) - 1:
                    @MISS@
                return i
            """,
            FIND=find,
            MISS=miss,
        )

    def variants(self, p):
        inside = "lo <= x < hi" if p["closed"] == "lower" else "lo < x <= hi"
        low_side = "x < edges[0]" if p["closed"] == "lower" else "x <= edges[0]"
        miss = "return -1" if p["outside"] == "minus_one" else f"return 0 if {low_side} else len(edges) - 2"
        return [
            src(
                """
            def bucket(x, edges):
                if len(edges) < 2:
                    raise ValueError("need two edges")
                for a, b in zip(edges, edges[1:]):
                    if not a < b:
                        raise ValueError("not increasing")
                for i in range(len(edges) - 1):
                    lo, hi = edges[i], edges[i + 1]
                    if @INSIDE@:
                        return i
                @MISS@
            """,
                INSIDE=inside,
                MISS=miss,
            )
        ]

    def misreadings(self, p):
        flip = dict(p, closed="upper" if p["closed"] == "lower" else "lower")
        other_out = dict(p, outside="clip" if p["outside"] == "minus_one" else "minus_one")
        return [
            ("closed-side", self.reference(flip)),
            ("outside-rule", self.reference(other_out)),
            (
                "no-increasing-check",
                self.reference(p).replace(" or any(a >= b for a, b in zip(edges, edges[1:]))", ""),
            ),
            ("non-strict-check", self.reference(p).replace("a >= b", "a > b")),
        ]

    def inputs(self, rng, p, n):
        out = []
        fixed = [[0, 10, 20], [-5, 0], [1, 2, 3, 4]]
        for edges in fixed:
            for x in [edges[0] - 1, edges[0], edges[0] + 1, edges[1], edges[-1] - 1, edges[-1], edges[-1] + 1]:
                out.append([x, edges])
        out += [[3, []], [3, [1]], [3, [1, 1, 5]], [3, [5, 1]]]
        while len(out) < n:
            m = rng.randint(2, 5)
            edges = sorted(rng.sample(range(-10, 15), m))
            if rng.random() < 0.06:
                edges[1] = edges[0]
            x = rng.choice(edges) + rng.choice([-1, 0, 0, 1]) if rng.random() < 0.7 else rng.randint(-15, 20)
            out.append([x, edges])
        return out

    def domain(self, p):
        return "`x` is an integer from -1000000 to 1000000 and `edges` a list of at most 20 integers in that range."

    def valid(self, p, args):
        return arity(args, 2) and is_int(args[0]) and is_int_list(args[1], max_len=20)
