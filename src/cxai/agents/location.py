"""Verbalize the maxima of a localization without inferring objects from them."""

import numpy as np


def peak_location(field, *, tokens=None) -> str:
    """Describe all tied maxima on an image grid or a sequence of tokens.

    Cell centers are expressed in normalized image coordinates. Thirds of
    each axis provide a coarse vocabulary only. No cells are segmented,
    counted as objects, or used to select crops.
    """
    a = np.asarray(field, dtype=float)
    if a.size == 0 or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Expected a nonempty nonnegative localization")
    if tokens is None and a.ndim != 2:
        raise ValueError("An image localization must be two-dimensional")
    if tokens is not None and a.shape != (len(tokens),):
        raise ValueError("Expected one relevance value per token")
    if a.min() == a.max():
        return "no location stands out"
    if tokens is not None:
        return " and ".join(
            f"“{tokens[i].strip() or '␣'}” (token {i+1})"
            for i in np.flatnonzero(a == a.max())
        )

    # A grid may have been expanded to input resolution by repeating cells.
    # An exact repetition factor divides the axis length and every index
    # where adjacent slices differ. Undo only such lossless replication.
    steps = []
    for axis, length in enumerate(a.shape):
        changes = np.flatnonzero(np.any(np.diff(a, axis=axis) != 0, axis=1 - axis)) + 1
        steps.append(int(np.gcd.reduce(changes, initial=length)))
    a = a[:: steps[0], :: steps[1]]
    centers = (np.argwhere(a == a.max()) + 0.5) / a.shape
    positions = np.unique((centers * 3).astype(int), axis=0)
    vertical = ("top", "middle", "bottom")
    horizontal = ("left", "center", "right")
    rows, columns = positions.T
    if a.shape[0] == 1 and len(positions) == 1:
        return horizontal[columns[0]]
    if a.shape[1] == 1 and len(positions) == 1:
        return vertical[rows[0]] + " of the image"
    if len(positions) > 1:
        if np.all(columns == columns[0]):
            return horizontal[columns[0]]
        if np.all(rows == rows[0]):
            return vertical[rows[0]] + " of the image"
    if len(positions) > 3:
        return "multiple locations"
    return " and ".join(
        "center" if y == x == 1 else f"{vertical[y]} {horizontal[x]}"
        for y, x in positions
    )
