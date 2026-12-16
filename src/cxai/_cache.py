"""Share intermediate values within a single call, including nested calls."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial, wraps

# One explanation can traverse the same composition through several components.
# Share its intermediate values only for this method, input object, and call.
_evaluation = ContextVar("cxai_evaluation", default=None)


def shared(operation, *, encoding=False):
    @wraps(operation)
    def evaluate(self, x):
        active = _evaluation.get()
        if active is None or active[1] is not x:
            return operation(self, x)
        # Base callbacks may still be bound to the fitted parent of an
        # extension. Reuse its features only when the encoding is unchanged.
        root = active[0]
        if root is not self and not (
            encoding
            and root._fit_id is self._fit_id
            and root.h is self.h
            and root.E is self.E
            and root.pi is self.pi
        ):
            return operation(self, x)
        values = active[2]
        if operation not in values:
            values[operation] = operation(self, x)
        return values[operation]

    return evaluate


shared_encoding = partial(shared, encoding=True)


@contextmanager
def shared_computations(method, x):
    token = _evaluation.set((method, x, {}))
    try:
        yield
    finally:
        _evaluation.reset(token)
