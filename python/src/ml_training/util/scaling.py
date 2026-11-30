"""Fit and apply the standardization used by trajectory models."""

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_scaler(values: np.ndarray) -> StandardScaler:
    """Fit standardization statistics to training values."""
    return StandardScaler().fit(values)


def scaler_parameters(scaler: StandardScaler) -> tuple[np.ndarray, np.ndarray]:
    """Return a fitted scaler's mean and scale."""
    mean = getattr(scaler, "mean_", None)
    scale = getattr(scaler, "scale_", None)
    if mean is None or scale is None:
        raise RuntimeError("Training scaler is not fitted.")
    return mean, scale


def scale_values(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Standardize values along their final feature dimension."""
    result = np.array(values, dtype=np.result_type(values.dtype, np.float32), copy=True)
    result -= mean.astype(result.dtype, copy=False)
    result /= scale.astype(result.dtype, copy=False)
    return result


def unscale_values(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Restore standardized values to their original units."""
    result = np.array(values, dtype=np.result_type(values.dtype, np.float32), copy=True)
    result *= scale.astype(result.dtype, copy=False)
    result += mean.astype(result.dtype, copy=False)
    return result
