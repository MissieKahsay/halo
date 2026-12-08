"""Dev shares no prompt with test, repeats none of its own, caps each family, and is the same every time it is built."""

from collections import Counter

from testwriter import devset, generate


def test_dev_is_disjoint_from_test_distinct_and_capped():
    test = generate.generate("heldout", 3_000_000, 22)
    a = devset.build(test, scan=88, per_family=3)
    b = devset.build(test, scan=88, per_family=3)
    test_prompts = {devset.user_prompt(i) for i in test}
    prompts = [devset.user_prompt(i) for i in a]
    assert a == b and a
    assert not set(prompts) & test_prompts
    assert len(prompts) == len(set(prompts))
    assert max(Counter(i["family"] for i in a).values()) <= 3
