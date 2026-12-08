"""The parts every function family shares: what a family declares, and the argument checks its contract uses."""

from __future__ import annotations

import random
import re
import textwrap

MAX_LIST = 40
MAX_STR = 80
MAX_INT = 10**6


class Family:
    """A family of functions sharing one shape, varied by parameters that change the contract.

    A family declares, for parameters p:
      entry          the function's name
      signature(p)   its Python signature line
      doc(p)         the contract the model reads: complete, so every valid input has one right answer
      reference(p)   the source of a correct implementation
      variants(p)    other correct implementations, written differently: a test that fails one over-specifies
      misreadings(p) plausible wrong implementations, each a way a programmer could misread the contract
      inputs(rng, p) arguments for differential testing: random ones and the family's edge cases
      valid(p, args) whether args are inside the declared types and sizes; a case outside them scores as wrong
      aliases        names an item may use instead of the entry's or a parameter's own (surface.py)
      invalid_raise  set when the implementations check their own inputs: the exception they raise outside the
                     contract, where a case counts as wrong whatever it expects
    """

    name: str = ""
    entry: str = ""
    aliases: dict[str, list[str]] = {}  # other names for the function, and for parameters the doc only backticks
    invalid_raise: str | None = None

    def sample_params(self, rng: random.Random) -> dict:
        raise NotImplementedError

    def signature(self, p: dict) -> str:
        raise NotImplementedError

    def doc(self, p: dict) -> str:
        raise NotImplementedError

    def reference(self, p: dict) -> str:
        raise NotImplementedError

    def variants(self, p: dict) -> list[str]:
        return []

    def misreadings(self, p: dict) -> list[tuple[str, str]]:
        return []

    def inputs(self, rng: random.Random, p: dict, n: int) -> list[list]:
        raise NotImplementedError

    def valid(self, p: dict, args: list) -> bool:
        raise NotImplementedError

    def domain(self, p: dict) -> str:
        """The inputs valid() accepts, in words, when doc(p) does not already say so: the contract states its domain."""
        return ""

    def contract(self, p: dict) -> str:
        """What the model reads: the doc, then the input domain."""
        return (self.doc(p) + " " + self.domain(p)).strip()

    def mutants(self, p: dict, ref: str, make) -> list[tuple[str, str]]:
        """The generated mutants of ref, made by make (testwriter.mutate.mutants). A family whose input checks are part
        of its code overrides this to keep them fixed."""
        return make(ref)


class Contracted(Family):
    """Functions written elsewhere (testwriter.external): every implementation starts with its input contract as
    asserts, so valid() accepts any case and the contract's AssertionError marks a case outside it."""

    name = "external"
    invalid_raise = "AssertionError"

    def valid(self, p, args):
        return True


def src(text: str, **subs) -> str:
    """Dedent a source template and substitute @NAME@ markers. A multi-line value is indented to its marker's
    line, keeping its own relative indentation (braces stay literal, unlike str.format)."""
    lines = []
    for line in (textwrap.dedent(text).strip("\n") + "\n").split("\n"):
        indent = line[: len(line) - len(line.lstrip())]
        for key, value in subs.items():
            marker = "@" + key + "@"
            if marker in line:
                body = textwrap.dedent(value).strip("\n").replace("\n", "\n" + indent)
                line = line.replace(marker, body)
        lines.append(line)
    out = "\n".join(lines)
    if re.search(r"@[A-Z_]+@", out):
        raise ValueError("unsubstituted marker in template: " + out)
    return out


# Argument checks. Booleans are excluded wherever an int is declared: in Python True == 1.


def is_int(x, lo: int = -MAX_INT, hi: int = MAX_INT) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and lo <= x <= hi


def is_str(x, max_len: int = MAX_STR, alphabet: str | None = None) -> bool:
    if not isinstance(x, str) or len(x) > max_len:
        return False
    if alphabet is None:
        return all(32 <= ord(c) < 127 for c in x)
    return all(c in alphabet for c in x)


def is_int_list(x, max_len: int = MAX_LIST, lo: int = -MAX_INT, hi: int = MAX_INT) -> bool:
    return isinstance(x, list) and len(x) <= max_len and all(is_int(v, lo, hi) for v in x)


def arity(args, n: int) -> bool:
    return isinstance(args, list) and len(args) == n
