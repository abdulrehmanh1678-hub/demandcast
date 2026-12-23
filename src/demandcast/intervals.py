"""Ranges around a forecast, learned from how far off the backtests were.

No bell curve is assumed for single days. Each past miss is divided by the size of the forecast
it belongs to, and the range is cut where the wanted share of those misses falls inside (split
conformal prediction, on signed misses).
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .backtest import Backtests
from .series import Frequency

# A forecast near zero would otherwise get a range of nearly nothing.
FLOOR = 0.3


def _size(forecast: np.ndarray, opened: np.ndarray) -> np.ndarray:
    """What a miss is measured against: the forecast, but at least a part of a typical open day's."""
    typical = np.where(opened, forecast, 0.0).sum(axis=-1, keepdims=True) / np.maximum(
        opened.sum(axis=-1, keepdims=True), 1
    )
    return np.maximum(forecast, FLOOR * typical)


def _quantile(sorted_scores: np.ndarray, share: float) -> float:
    """The conformal quantile: one rank further out than the plain one, to be right with few scores."""
    count = len(sorted_scores)
    rank = int(np.ceil((count + 1) * share)) - 1 if share > 0.5 else int(np.floor((count + 1) * share)) - 1
    return float(sorted_scores[np.clip(rank, 0, count - 1)])


@dataclass(frozen=True)
class Ranges:
    low: float
    high: float
    total: float
    level: float

    @classmethod
    def learn(cls, tests: Backtests, folds: np.ndarray, key: str, frequency: Frequency, level: float) -> "Ranges":
        forecast, actual, opened = tests.forecasts[key][folds], tests.actual[folds], tests.open[folds]
        size = _size(forecast, opened)
        use = opened & (size > 0)
        scores = np.sort(((actual - forecast)[use]) / size[use])
        if len(scores) == 0:
            return cls(0.0, 0.0, 0.0, level)
        tail = (1 - level) / 2

        # Misses on the total: few and overlapping, so a t distribution with as many degrees
        # of freedom as there are separate periods stands in for quantiles.
        expected = forecast.sum(axis=1)
        good = expected > 0
        if not good.any():
            return cls(_quantile(scores, tail), _quantile(scores, 1 - tail), 0.0, level)
        relative = (actual.sum(axis=1)[good] - expected[good]) / expected[good]
        separate = max(2.0, len(relative) * frequency.step / tests.horizon)
        spread = float(np.sqrt(np.mean(relative**2)))
        reach = float(stats.t.ppf(1 - tail, separate)) * spread
        return cls(_quantile(scores, tail), _quantile(scores, 1 - tail), reach, level)

    def around(self, forecast: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        opened = forecast > 0
        size = np.where(opened, _size(forecast, opened), 0.0)
        return np.maximum(forecast + min(self.low, 0.0) * size, 0.0), forecast + max(self.high, 0.0) * size

    def around_total(self, forecast: np.ndarray) -> tuple[float, float]:
        total = float(forecast.sum())
        return max(total * (1 - self.total), 0.0), total * (1 + self.total)
