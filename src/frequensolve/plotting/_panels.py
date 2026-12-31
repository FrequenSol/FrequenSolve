"""Shared layout for titled comparison plots."""

from numbers import Integral


def panel_shape(count: int, ncols: int | None) -> tuple[int, int]:
    """Arrange the supplied panels in insertion order, one row by default."""
    if not count:
        raise ValueError("Provide at least one panel")
    if ncols is None:
        return 1, count
    if (
        isinstance(ncols, bool)
        or not isinstance(ncols, Integral)
        or not 1 <= ncols <= count
    ):
        raise ValueError("ncols must be an integer between 1 and the number of panels")
    return (count + ncols - 1) // ncols, ncols
