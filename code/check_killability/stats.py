from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import stats


def _as_float_array(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.ndim != 1:
        raise ValueError("expected a 1-D sequence of scores")
    if arr.size == 0:
        raise ValueError("expected at least one score")
    return arr


def pooled_std(a: Sequence[float], b: Sequence[float]) -> float:
    x = _as_float_array(a)
    y = _as_float_array(b)
    n1, n2 = x.size, y.size
    if n1 + n2 < 3:
        return 0.0
    s1 = float(x.std(ddof=1)) if n1 > 1 else 0.0
    s2 = float(y.std(ddof=1)) if n2 > 1 else 0.0
    numerator = (n1 - 1) * s1 * s1 + (n2 - 1) * s2 * s2
    denominator = n1 + n2 - 2
    if denominator <= 0:
        return 0.0
    return math.sqrt(numerator / denominator)


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    x = _as_float_array(a)
    y = _as_float_array(b)
    denom = pooled_std(x, y)
    if denom == 0.0:
        return 0.0 if float(x.mean()) == float(y.mean()) else float("inf")
    return abs(float(x.mean()) - float(y.mean())) / denom


def signed_cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    x = _as_float_array(a)
    y = _as_float_array(b)
    denom = pooled_std(x, y)
    if denom == 0.0:
        return 0.0 if float(x.mean()) == float(y.mean()) else float("inf")
    return (float(x.mean()) - float(y.mean())) / denom


def p_value(a: Sequence[float], b: Sequence[float]) -> float:
    x = _as_float_array(a)
    y = _as_float_array(b)
    if x.size < 2 or y.size < 2:
        return 1.0 if float(x.mean()) == float(y.mean()) else 0.0
    if np.all(x == x[0]) and np.all(y == y[0]):
        return 1.0 if x[0] == y[0] else 0.0
    result = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
    pv = float(result.pvalue)
    if math.isnan(pv):
        return 1.0
    return pv
