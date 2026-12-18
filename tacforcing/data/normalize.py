# Based on code from Physical Intelligence’s openpi project, licensed under Apache-2.0.
# Adapted from https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/shared/normalize.py
# Modified for TacForcing to compute and load UniVTAC state and action statistics.

import json
from dataclasses import asdict, dataclass

import numpy as np

from tacforcing.config import TASKS


@dataclass
class NormStats:
    mean: np.ndarray
    std: np.ndarray
    q01: np.ndarray
    q99: np.ndarray

    def normalize(self, values):
        return (values - self.q01) / (self.q99 - self.q01 + 1e-6) * 2 - 1

    def unnormalize(self, values):
        return (values + 1) / 2 * (self.q99 - self.q01 + 1e-6) + self.q01


class RunningStats:
    def __init__(self):
        self._count = 0
        self._mean = None
        self._mean_of_squares = None
        self._min = None
        self._max = None
        self._histograms = None
        self._bin_edges = None
        self._num_quantile_bins = 5000

    def update(self, batch: np.ndarray) -> None:
        batch = batch.reshape(-1, batch.shape[-1])
        num_elements, vector_length = batch.shape
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            self._histograms = [np.zeros(self._num_quantile_bins) for _ in range(vector_length)]
            self._bin_edges = [
                np.linspace(self._min[i] - 1e-10, self._max[i] + 1e-10, self._num_quantile_bins + 1)
                for i in range(vector_length)
            ]
        else:
            if vector_length != self._mean.size:
                raise ValueError("The length of new vectors does not match the initialized vector length.")
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
            max_changed = np.any(new_max > self._max)
            min_changed = np.any(new_min < self._min)
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)

            if max_changed or min_changed:
                self._adjust_histograms()

        self._count += num_elements

        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)

        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (
            num_elements / self._count
        )

        self._update_histograms(batch)

    def get_statistics(self) -> NormStats:
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")

        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return NormStats(mean=self._mean, std=stddev, q01=q01, q99=q99)

    def _adjust_histograms(self):
        for i in range(len(self._histograms)):
            old_edges = self._bin_edges[i]
            new_edges = np.linspace(self._min[i], self._max[i], self._num_quantile_bins + 1)

            new_hist, _ = np.histogram(old_edges[:-1], bins=new_edges, weights=self._histograms[i])

            self._histograms[i] = new_hist
            self._bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        for i in range(batch.shape[1]):
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def _compute_quantiles(self, quantiles):
        results = []
        for q in quantiles:
            target_count = q * self._count
            q_values = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                cumsum = np.cumsum(hist)
                idx = np.searchsorted(cumsum, target_count)
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results


def compute_stats(paths):
    import pyarrow.parquet as pq

    columns = {"state": "observation.state", "actions": "action"}
    accumulators = {key: RunningStats() for key in columns}
    for path in paths:
        table = pq.read_table(path, columns=list(columns.values()))
        for key, column in columns.items():
            values = np.asarray(table[column].to_pylist(), dtype=np.float32)
            if values.ndim != 2 or values.shape[1] != 8 or not np.isfinite(values).all():
                raise ValueError(f"Invalid {column} in {path}")
            accumulators[key].update(values)
    return {key: value.get_statistics() for key, value in accumulators.items()}


def save_stats(path, stats):
    data = {k: {name: a.tolist() for name, a in asdict(s).items()} for k, s in stats.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"norm_stats": data}, indent=2, allow_nan=False) + "\n")


def load_stats(path):
    data = json.loads(path.read_text())["norm_stats"]
    return {
        key: NormStats(**{name: np.asarray(values) for name, values in data[key].items()})
        for key in ("state", "actions")
    }


def load_checkpoint_stats(checkpoint, task, *, episodes=None):
    if checkpoint.name in TASKS and checkpoint.name != task:
        raise ValueError(f"Checkpoint for {checkpoint.name} cannot be used for {task}")
    assets = checkpoint / "assets"
    path = assets / "norm_stats.json"
    if path.is_file():
        return load_stats(path)

    # Older checkpoints stored statistics in a task-specific subdirectory.
    count = episodes if episodes is not None else "*"
    matches = list(assets.glob(f"univtac_{task}_first{count}/norm_stats.json"))
    if not matches:
        raise FileNotFoundError(path)
    if len(matches) != 1:
        raise ValueError(f"Multiple sets of normalization statistics for {task} in {assets}")
    return load_stats(matches[0])
