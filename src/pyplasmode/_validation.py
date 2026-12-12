"""Check integer settings, row indices and feature identifiers."""

from collections.abc import Callable
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray


def integer(value: object, name: str, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def identities(values: tuple[str, ...], name: str, *, allow_empty: bool = False) -> None:
    if (not values and not allow_empty) or any(
        not isinstance(value, str) or not value or value.strip() != value for value in values
    ):
        raise ValueError(f"{name} must contain non-empty normalized strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must be unique")


def indices(values: ArrayLike, name: str) -> NDArray[np.int64]:
    array = np.asarray(values)
    if array.ndim != 1 or not array.size or array.dtype.kind not in "iu" or np.any(array < 0):
        raise ValueError(f"{name} must contain non-negative integer indices")
    if np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} exceeds the supported index range")
    return np.array(array, dtype=np.int64, copy=True)


_MIN_STANDARDIZED_STD = 1e-150
RELATIVE_TOLERANCE = 1e-12


def _precision_error(
    values: NDArray[np.float64],
    name: str,
    error_type: type[Exception],
    precision_hint: Callable[[NDArray[np.float64]], str] | None,
) -> Exception:
    hint = (
        "Subtract a constant or rescale the input before converting to float64."
        if precision_hint is None
        else precision_hint(values)
    )
    return error_type(f"{name} cannot be standardised without losing precision. {hint}")


def standardized_ok(
    values: NDArray[np.float64], atol: float = RELATIVE_TOLERANCE, rtol: float = 1e-10
) -> bool:
    """Return whether a 1D vector is finite with mean zero and unit standard deviation."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        return bool(
            np.isfinite(values).all()
            and abs(float(np.mean(values))) <= atol
            and np.isclose(float(np.std(values)), 1.0, rtol=rtol, atol=atol)
        )


def check_standardizable(
    values: NDArray[np.float64],
    *,
    name: str,
    error_type: type[Exception] = ValueError,
    reference_scale: float = 0.0,
    precision_hint: Callable[[NDArray[np.float64]], str] | None = None,
) -> tuple[NDArray[np.float64], float]:
    """Refuse a non-constant 1D vector that loses precision under float64 standardisation."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        shifted = values - values[0]
        spread = float(np.std(shifted))
        peak = max(float(np.max(np.abs(values))), float(reference_scale))
    if (
        not np.isfinite(shifted).all()
        or not np.isfinite(spread)
        or not np.isfinite(peak)
        or spread < _MIN_STANDARDIZED_STD
        or spread <= RELATIVE_TOLERANCE * peak
    ):
        raise _precision_error(values, name, error_type, precision_hint)
    return shifted, spread


def standardize_1d(
    values: NDArray[np.float64],
    *,
    name: str,
    error_type: type[Exception] = ValueError,
    reference_scale: float = 0.0,
    precision_hint: Callable[[NDArray[np.float64]], str] | None = None,
) -> tuple[NDArray[np.float64], float, float, float]:
    """Standardise a finite 1D array, returning `(z, origin, center, scale)`."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise error_type(f"{name} must be a finite non-empty one-dimensional array")
    if np.all(array == array[0]):
        return np.zeros_like(array), 0.0, float(array[0]), 0.0
    shifted, spread = check_standardizable(
        array,
        name=name,
        error_type=error_type,
        reference_scale=reference_scale,
        precision_hint=precision_hint,
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mean, scale = float(np.mean(array)), float(np.std(array))
        if np.isfinite(mean) and np.isfinite(scale) and scale > 0.0:
            z = (array - mean) / scale
            if standardized_ok(z):
                return z, 0.0, mean, scale
        origin, center = float(array[0]), float(np.mean(shifted))
        z = (shifted - center) / spread
    if not standardized_ok(z, atol=1e-10, rtol=1e-8):
        raise _precision_error(array, name, error_type, precision_hint)
    return z, origin, center, spread
