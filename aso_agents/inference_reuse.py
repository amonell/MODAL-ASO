"""Discard duplicate forward passes inside one fixed SpliceTransformer evaluation."""

from collections import OrderedDict
from types import MethodType
from weakref import ref

import numpy as np

_ENTRY_BYTES = 1 << 20
_CAPACITY = 4


def reuse_identical_inputs(driver) -> None:
    """For a freshly loaded, fixed model only. Keep alignment and all scoring per row.

    Deletion and replacement both request the reference, then their own alternative.
    Reuse an exact numeric input on this instance while its models stay in eval mode.
    Never retain a GPU model through a bound method or a module-level cache.
    """
    compute = getattr(driver, "calc_single_sequence", None)
    if not isinstance(compute, MethodType) or compute.__self__ is not driver:
        return
    try:
        owner = ref(driver)
    except TypeError:
        return
    # Some drivers install an instrumented method on the instance. Replacing
    # it can drop the only strong reference to its function. Keep the function
    # alive without retaining the bound instance.
    original = compute.__func__
    recent = OrderedDict()
    previous = ()

    def evaluate(seq, encode=False):
        nonlocal previous
        instance = owner()
        if instance is None:
            raise ReferenceError("The prediction driver has been released.")
        call = MethodType(original, instance)
        models = getattr(instance, "models", None)
        if not isinstance(models, (tuple, list)) or not models or any(
            getattr(model, "training", None) is not False for model in models
        ):
            recent.clear()
            previous = ()
            return call(seq, encode=encode)
        if len(models) != len(previous) or any(a is not b for a, b in zip(models, previous)):
            recent.clear()
            previous = tuple(models)
        if (encode is not False or type(seq) is not np.ndarray or seq.ndim != 2
                or seq.shape[1] != 4 or seq.dtype.kind not in "iu" or not seq.flags.c_contiguous
                or not 0 < seq.nbytes < _ENTRY_BYTES):
            return call(seq, encode=encode)
        key = (seq.dtype.str, seq.shape, seq.strides, seq.tobytes())
        if key in recent:
            recent.move_to_end(key)
            return recent[key].copy(order="K")
        output = call(seq, encode=encode)
        if (type(output) is np.ndarray and output.dtype.kind == "f"
                and output.ndim == 2 and 0 < output.nbytes <= _ENTRY_BYTES - seq.nbytes):
            if len(recent) == _CAPACITY:
                recent.popitem(last=False)
            recent[key] = output.copy(order="K")
        return output

    try:
        driver.calc_single_sequence = evaluate
    except (AttributeError, TypeError):
        # Some installations expose a read-only method. Keep their original path.
        return
