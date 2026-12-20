"""Only exact input repeats in one deterministic evaluation may skip work."""
from types import MethodType, SimpleNamespace
from weakref import ref

import numpy as np
import pytest

from aso_agents.inference_reuse import reuse_identical_inputs


class Driver:
    def __init__(self):
        self.models = [SimpleNamespace(training=False)]
        self.calls = 0

    def calc_single_sequence(self, seq, encode=False):
        self.calls += 1
        return np.asarray(seq, dtype=np.float32).T.copy().T + self.calls


def block():
    return np.eye(4, dtype=np.int64)


def test_repeat_preserves_values_without_sharing_either_array():
    driver = Driver()
    reuse_identical_inputs(driver)
    data = block()
    original = driver.calc_single_sequence(data, encode=False)
    expected = original.copy()
    data[:] = 9
    original[:] = -1
    second = driver.calc_single_sequence(block())
    np.testing.assert_array_equal(expected, second)
    second[:] = 5
    np.testing.assert_array_equal(expected, driver.calc_single_sequence(block()))
    assert driver.calls == 1
    driver.calc_single_sequence(data)
    assert driver.calls == 2


def test_independent_calls_for_distinct_inputs_and_driver_instances():
    for _ in range(2):
        driver = Driver()
        reuse_identical_inputs(driver)
        for array in (block(), block().astype("int8"), block()[1:], block() + 1):
            driver.calc_single_sequence(array)
        driver.calc_single_sequence(block())
        assert driver.calls == 4
        driver.calc_single_sequence(block() + 2)
        driver.calc_single_sequence(block().astype("int8"))
        assert driver.calls == 6  # The least recently used entry was evicted.
        weak = ref(driver)
        del driver
        assert weak() is None


def test_instance_method_survives_replacement_and_does_not_retain_the_driver():
    driver = Driver()

    def instrument(instance):
        def count(self, seq, encode=False):
            return Driver.calc_single_sequence(self, seq, encode=encode)
        instance.calc_single_sequence = MethodType(count, instance)

    instrument(driver)
    reuse_identical_inputs(driver)
    evaluate = driver.calc_single_sequence
    np.testing.assert_array_equal(evaluate(block()), evaluate(block()))
    assert driver.calls == 1
    weak = ref(driver)
    del driver
    assert weak() is None
    with pytest.raises(ReferenceError):
        evaluate(block())


@pytest.mark.parametrize("array", [
    block()[:2, :2].copy(), block()[:, ::-1], [1, 2, 3],
    block().astype(float), np.zeros((100_000, 4), dtype=np.int64),
])
def test_unrecognized_inputs_and_oversized_requests_bypass_reuse(array):
    driver = Driver()
    reuse_identical_inputs(driver)
    for _ in range(2):
        driver.calc_single_sequence(array)
    assert driver.calls == 2


def test_training_or_new_weights_discard_prior_entries():
    driver = Driver()
    reuse_identical_inputs(driver)
    for _ in range(2):
        driver.calc_single_sequence(block())
    assert driver.calls == 1
    driver.models[0].training = True
    for _ in range(2):
        driver.calc_single_sequence(block())
    assert driver.calls == 3
    driver.models[0].training = False
    driver.calc_single_sequence(block())
    driver.models = [SimpleNamespace(training=False)]
    driver.calc_single_sequence(block())
    assert driver.calls == 5


def test_no_reuse_on_encoding_or_missing_model_metadata():
    reuse_identical_inputs(SimpleNamespace())
    driver = Driver()
    reuse_identical_inputs(driver)
    for _ in range(2):
        driver.calc_single_sequence(block(), encode=True)
    driver.models = []
    for _ in range(2):
        driver.calc_single_sequence(block())
    assert driver.calls == 4


def test_exceptions_do_not_become_cached_answers():
    class Interrupted(Driver):
        def calc_single_sequence(self, seq, encode=False):
            result = super().calc_single_sequence(seq, encode)
            if self.calls == 1:
                raise TimeoutError("interrupted")
            return result

    driver = Interrupted()
    reuse_identical_inputs(driver)
    with pytest.raises(TimeoutError):
        driver.calc_single_sequence(block())
    driver.calc_single_sequence(block())
    driver.calc_single_sequence(block())
    assert driver.calls == 2
