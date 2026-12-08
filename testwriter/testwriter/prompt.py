"""The prompt a model sees for an item: the signature and the contract, never an implementation."""

from __future__ import annotations

SYSTEM = (
    "You write unit tests from a specification. You never see the implementation: several implementations "
    "will be run against your tests, and you only know the contract they must follow."
)

TEMPLATE = """Write test cases for this Python function.

```python
{signature}
```

Contract: {doc}

Your tests will be run against several implementations. Every correct implementation must pass all of your cases, \
and you should make as many incorrect implementations as possible fail. Incorrect implementations contain the kind \
of mistakes programmers make: off-by-one errors, wrong boundaries, wrong tie-breaking, missing error checks, \
misread rules.

Write at most {budget} cases. Each case is a JSON object with "args", the list of positional arguments, and either \
"expected", the exact return value, or "raises", the name of the exception the call must raise (for example \
"ValueError"). "args" always lists every argument, even when there is one: for def f(xs: list[int], k: int) the \
call f([3, 1], 2) is "args": [[3, 1], 2], and for def g(xs: list[int]) the call g([3, 1]) is "args": [[3, 1]]. \
Use JSON values: null for None, true and false for booleans, lists for lists. Every argument must be one the \
contract allows: a case outside its stated inputs counts as wrong, and so does a case whose expected value or \
exception is wrong. One wrong case makes the whole suite useless, so only write cases you are sure of.

You may reason first. End your reply with one ```json block holding the list of cases."""


# Prompt-only baselines: the standard prompt with worked examples, a checklist, or both, put before its last paragraph.
# The examples are the witness suites of the first item of the first three train families in train-0.jsonl, so no
# evaluation contract appears in them. Only the eval reads a variant (TESTWRITER_PROMPT); training data and the
# contamination check always use the standard prompt.
EXAMPLES = """Here are three suites for other functions, each entirely correct. Yours should be as careful.

```python
def batch_items(items: list[int], size: int) -> list[list[int | None]]
```

Contract: Split `items` into consecutive chunks of length `size`, keeping their order, and return the list of \
chunks. If the last chunk is shorter than size, keep it as it is. An empty `items` gives []. Raise ValueError if \
size < 1. `items` is a list of at most 40 integers, each from -1000000 to 1000000, and `size` is an integer from \
-100 to 100.

```json
[{"args": [[1, 2], 5], "expected": [[1, 2]]}, {"args": [[], 1], "expected": []}, {"args": [[1, 2, 3], 0], "raises": "ValueError"}]
```

```python
def select_kth(values: list[int], k: int) -> int | None
```

Contract: Return the k-th largest value in `values`, counting k from 1. Equal values count separately, so \
[5, 5, 3] has 5 as both its first and second largest. If there are fewer than k such values, return -1. Raise \
ValueError if k < 1. `values` is a list of at most 40 integers, each from -1000000 to 1000000, and `k` is an \
integer from -100 to 100.

```json
[{"args": [[4, 2, -4, 1, 2, 0], 5], "expected": 0}, {"args": [[], 0], "raises": "ValueError"}, {"args": [[4], 2], "expected": -1}]
```

```python
def union_intervals(intervals: list[list[int]]) -> list[list[int]]
```

Contract: Merge the intervals in `intervals` and return the result sorted by start. Each interval [start, end] \
covers start up to but not including end. Intervals are merged only if they overlap, so [1, 3] and [3, 5] stay \
separate. An interval with start == end is empty and is left out. Raise ValueError if any interval has \
start > end. The input list is not modified. `intervals` is a list of at most 30 intervals, each a list of two \
integers from -1000000 to 1000000.

```json
[{"args": [[[7, 8], [9, 12], [3, 4], [6, 9]]], "expected": [[3, 4], [6, 9], [9, 12]]}, {"args": [[[5, 1]]], "raises": "ValueError"}]
```"""

CHECKLIST = """Before you write the cases, work through the contract:
1. List every rule it states, every input range it gives and every error it names.
2. For each rule, choose an input that tests that rule alone, and inputs at each boundary and just inside it.
3. Include the smallest and emptiest inputs the contract allows, and ties, duplicates and negative values where it \
allows them.
4. Work out each expected value step by step from the contract, then check it once more.
5. Leave out any case you are not sure of: one wrong case fails the whole suite."""

_LAST = "You may reason first."
VARIANTS = {
    "standard": TEMPLATE,
    "examples": TEMPLATE.replace(_LAST, EXAMPLES.replace("{", "{{").replace("}", "}}") + "\n\n" + _LAST),
    "checklist": TEMPLATE.replace(_LAST, CHECKLIST + "\n\n" + _LAST),
    "both": TEMPLATE.replace(
        _LAST, EXAMPLES.replace("{", "{{").replace("}", "}}") + "\n\n" + CHECKLIST + "\n\n" + _LAST
    ),
}


def messages(item: dict, variant: str = "standard") -> list[dict]:
    user = VARIANTS[variant].format(signature=item["signature"], doc=item["doc"], budget=item["budget"])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
