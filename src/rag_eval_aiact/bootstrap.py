"""Confidence intervals (PROTOCOL.md section 8).

Percentile bootstrap over questions, 10,000 resamples. Every call starts its own
generator from seed 0, so each interval is reproducible on its own and does not
depend on which intervals were computed before it.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

RESAMPLES = 10_000
SEED = 0
LEVEL = 0.95


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def _resample_indices(n: int, resamples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def _percentiles(means: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_mean(
    values: Sequence[float], resamples: int = RESAMPLES, seed: int = SEED, level: float = LEVEL
) -> Interval:
    """Mean of per-question values with a percentile bootstrap interval."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("no values to bootstrap")
    means = data[_resample_indices(data.size, resamples, seed)].mean(axis=1)
    return Interval(float(data.mean()), *_percentiles(means, level))


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], resamples: int = RESAMPLES, seed: int = SEED, level: float = LEVEL
) -> Interval:
    """Mean of a - b over the same questions, resampling questions (not the two lists separately)."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs one value per question in both lists")
    return bootstrap_mean(np.asarray(a, dtype=float) - np.asarray(b, dtype=float), resamples, seed, level)


def wilson(successes: int, n: int, level: float = LEVEL) -> Interval:
    """Wilson score interval for a proportion."""
    if n == 0:
        raise ValueError("no trials")
    z = _normal_quantile(1 - (1 - level) / 2)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half))


def _normal_quantile(q: float) -> float:
    """Inverse standard normal CDF by bisection on math.erf; exact enough for z of 0.975 (1.95996...)."""
    low, high = -10.0, 10.0
    for _ in range(200):
        mid = (low + high) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < q:
            low = mid
        else:
            high = mid
    return (low + high) / 2
