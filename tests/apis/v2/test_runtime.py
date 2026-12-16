"""The per-process counts of `dfo_apis.v2.runtime`: open waits."""

from contextlib import ExitStack

import pytest

from dfo_apis.v2.runtime import OpenWaits


@pytest.mark.parametrize(
    ("held", "caller", "admitted"),
    [
        (["a", "a"], "a", True),
        (["a", "a", "a"], "a", False),
        (["a", "a", "a"], "b", True),
        (["a", "b", "c", "d"], "e", False),
    ],
)
def test_a_wait_is_open_while_its_caller_and_the_instance_have_room(held, caller, admitted):
    waits = OpenWaits(limit=3, instance_limit=4)
    with ExitStack() as stack:
        assert all(stack.enter_context(waits.holding(key)) for key in held)
        with waits.holding(caller) as opened:
            assert opened is admitted
    with waits.holding(caller) as reopened:
        assert reopened
