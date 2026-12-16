"""Build independent extensions of fitted realizations."""

from functools import wraps


def extension(build):
    """Bind the recipe's callbacks to a new realization with the same fitted parameters."""

    @wraps(build)
    def apply(method, *args, **kwargs):
        result = method._branch()
        build(result, *args, **kwargs)
        return result

    return apply
