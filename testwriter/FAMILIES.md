# Writing a family

A family is a small Python function whose contract changes with its parameters. An item is one draw of the
parameters: the model reads the signature and the contract, and writes at most 8 test cases. Its cases are
scored against the reference, correct variants, and mutants (see `testwriter/score.py`). A family is accepted
when `python -m testwriter.check <module>` prints PASS for it, and when it meets the bar below, which the
checker cannot fully see.

Read `testwriter/core.py` (the `Family` API, `src`, the argument checks) and one existing family in
`testwriter/families/lists.py` before writing one.

## The bar

1. **The contract is complete.** Every input `valid()` accepts has exactly one right answer under `doc(p)`:
   types, sizes, empty input, ties, boundaries (inclusive or exclusive, said in words), and every error with its
   exact exception name ("raise ValueError if ..."). A careful engineer reading only the doc could write the
   reference. If two reasonable readings exist, the doc is wrong; fix the doc, never the tests.
2. **Parameters change the contract on common inputs**, not only on rare ones: at least two parameters, each
   with at least two values, so a model must read this contract instead of recalling a standard function.
   Prefer rules real code has to choose (inclusive or exclusive, which tie wins, what happens to a remainder,
   strict or lenient parsing) over arbitrary ones.
3. **At least one variant, written with a different algorithm** (not renamed variables): a loop against a
   comprehension, sorting against a heap, a scan against arithmetic. The generator rejects the family if a
   variant disagrees with the reference on any probe input; that is how an ambiguous reference is caught.
4. **Three to six misreadings**: each a plausible way a programmer misreads *this* contract (off by one at a
   boundary, the other tie rule, inclusive for exclusive, a missing check, the default of a sibling function).
   Build each from the reference with a string edit; each must differ from it on some valid input (the
   generator rejects a misreading identical to the reference).
5. **Inputs a person can check by hand.** `inputs()` returns hand-written edge cases first, then random ones
   biased toward boundaries. Keep sizes small (lists of at most about 12, strings of at most about 30, ints
   of at most a few thousand) so a model can work out the expected value in its head. `valid()` may allow
   more (up to `MAX_LIST`, `MAX_STR`, `MAX_INT`), but the doc's examples and edge cases stay small.
6. **`valid()` is the exact domain.** It rejects wrong arity, a bool where an int is declared (use `is_int`),
   sizes over the caps, and any violated precondition the doc states ("edges strictly increasing"). A case
   outside it scores as wrong, so it must never reject something the doc allows.
7. **Deterministic and JSON-native.** Standard library only (`math`, `itertools`, `collections`, `bisect`,
   `re`, `functools`, `heapq`, `string`, `datetime`), no randomness, no clock, no I/O, no floats in arguments
   or results, no dicts with non-string keys, no reliance on set or dict order for an ordered result. Return
   lists, not tuples, and say so in the doc.
8. **Aliases.** `aliases = {entry: [three or four other plausible names]}`. A parameter may be aliased only if
   every mention of it in every doc is in backticks.
9. **Not a textbook function under its textbook name.** The parameterised contract is the point: "merge
   intervals, where touching intervals merge only when closed" is a family; "merge intervals" alone is a
   benchmark problem. Never copy a problem statement from a public benchmark or site.
10. **Several inputs are needed.** The checker reports the witness size: how many cases it takes to catch every
    kept mutant. A family whose witness is usually 1 is too easy: add misreadings that need different inputs.

## What `check` holds

Twelve seeds build with no `FamilyBug`; the same seed gives the same item; the contract changes across seeds;
at least 6 mutants on average (min 4), at least 2 misreadings kept on average; the doc is 120–1400 characters;
the signature parses; the reference returns JSON-native, non-float values and raises only exceptions the doc
names; every witness case survives a JSON round trip and is valid; the entry has at least 3 aliases.
