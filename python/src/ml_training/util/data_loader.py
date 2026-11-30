"""Load trajectory CSV data and prepare model-ready datasets and DataLoaders.

Input data is grouped by ``flight_path_id`` and split by whole flight paths.
Windows are built only from positions sampled exactly one second apart, so a
history or forecast never crosses a flight boundary or a timestamp gap.
"""

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, Dataset

from .scaling import fit_scaler, scale_values, scaler_parameters
from .training_config import TrainingConfig


class PositionWindows(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Make feature-history to position-forecast examples from continuous runs.

    Flight paths should be split into training and validation sets before
    constructing datasets, so windows from one flight cannot occur in both.
    Each input contains ``history_seconds`` rows of features. Targets sample
    the future at ``forecast_interval_seconds`` intervals through the
    ``forecast_horizon_seconds`` endpoint.
    When overlap is disabled, forecast targets are disjoint; input histories
    may still overlap.

    Attributes:
        segments: Dictionaries containing scaled feature and position runs
            plus raw position targets, kept separate by path and time gaps.
        cumulative_window_counts: Cumulative number of valid windows through
            each segment, used to map a dataset index to its segment.
        history_seconds: Number of rows returned in each input window.
        forecast_horizon_seconds: Total future duration represented by targets.
        forecast_interval_seconds: Seconds between output target positions.
        forecast_steps: Number of target positions in each forecast.
        allow_overlap: Whether consecutive forecast targets may overlap.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        feature_scaler: StandardScaler,
        position_scaler: StandardScaler,
        config: TrainingConfig,
        allow_overlap: bool,
    ) -> None:
        """Create windows from the supplied path data.

        Args:
            data: Timestamp-ordered observations with ``time``,
                ``flight_path_id``, and all requested feature and output columns.
            feature_scaler: Fitted scaler for model input features.
            position_scaler: Fitted scaler for predicted output positions.
            config: Validated feature and position columns and window timing.
            allow_overlap: If false, advance by the full forecast horizon.

        Raises:
            ValueError: If forecast timing is invalid or no uninterrupted run
                can supply a full window.
        """
        history_seconds = config.history_seconds
        forecast_horizon_seconds = config.forecast_horizon_seconds
        forecast_interval_seconds = config.forecast_interval_seconds
        if forecast_horizon_seconds <= 0 or forecast_interval_seconds <= 0:
            raise ValueError("Forecast horizon and interval must be positive.")
        if forecast_horizon_seconds % forecast_interval_seconds != 0:
            raise ValueError(
                "Forecast horizon must be divisible by the forecast interval."
            )

        forecast_offsets = np.arange(
            forecast_interval_seconds - 1,
            forecast_horizon_seconds,
            forecast_interval_seconds,
        )
        self.allow_overlap = allow_overlap
        self.window_stride = 1 if allow_overlap else forecast_horizon_seconds
        feature_mean, feature_scale = scaler_parameters(feature_scaler)
        position_mean, position_scale = scaler_parameters(position_scaler)
        # Each segment is a continuous run; a flight path or timestamp gap
        # always starts a separate run.
        self.segments: list[dict[str, np.ndarray]] = []
        # Cumulative counts allow global dataset indices to be mapped to runs.
        self.cumulative_window_counts: list[int] = []
        window_count = 0

        for _, path in data.groupby("flight_path_id", sort=False):
            elapsed_seconds = path["time"].diff().dt.total_seconds().to_numpy()
            features = path[config.feature_columns].to_numpy(dtype=np.float32)
            positions = path[config.position_columns].to_numpy(dtype=np.float32)
            # The first diff is NaN, which also starts the first run; all later
            # non-one-second intervals mark a gap between continuous samples.
            breaks = np.flatnonzero(elapsed_seconds[1:] != 1.0) + 1

            for feature_run, position_run in zip(
                np.split(features, breaks),
                np.split(positions, breaks),
            ):
                valid_starts = (
                    len(feature_run) - history_seconds - forecast_horizon_seconds + 1
                )
                if valid_starts <= 0:
                    continue
                count = (valid_starts - 1) // self.window_stride + 1
                # Apply training-only scalers consistently to both data splits.
                scaled_features = scale_values(feature_run, feature_mean, feature_scale)
                scaled_positions = scale_values(
                    position_run, position_mean, position_scale
                )
                # Keep raw targets as well: distance metrics need geographic
                # coordinates, while model loss uses standardized positions.
                self.segments.append(
                    {
                        "scaled_features": scaled_features,
                        "scaled_positions": scaled_positions,
                        "raw_positions": position_run,
                    }
                )
                window_count += count
                self.cumulative_window_counts.append(window_count)

        if not self.cumulative_window_counts:
            raise ValueError(
                "No uninterrupted one-second path is long enough for "
                f"{history_seconds} seconds of history and "
                f"{forecast_horizon_seconds} seconds of future positions."
            )

        self.history_seconds = history_seconds
        self.forecast_horizon_seconds = forecast_horizon_seconds
        self.forecast_interval_seconds = forecast_interval_seconds
        self.forecast_steps = len(forecast_offsets)
        self.forecast_offsets = forecast_offsets

    def __len__(self) -> int:
        """Return the number of valid history-to-forecast windows."""
        return self.cumulative_window_counts[-1]

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return a scaled history, scaled target, and original position target.

        Args:
            index: Global window index in this dataset.

        Returns:
            The history is shaped ``[history_seconds, input_features]``; both
            targets are shaped ``[forecast_steps, output_positions]``.
        """
        if index < 0 or index >= len(self):
            raise IndexError("Position window index out of range.")
        # Find which continuous run contains this window index.
        segment_index = bisect_right(self.cumulative_window_counts, index)
        # Convert the global index to an offset local to that run.
        previous_count = (
            self.cumulative_window_counts[segment_index - 1] if segment_index > 0 else 0
        )
        start = (index - previous_count) * self.window_stride
        segment = self.segments[segment_index]
        scaled_features = segment["scaled_features"]
        scaled_positions = segment["scaled_positions"]
        # Split the run's 2-D arrays into a history of feature rows and future
        # position rows. The DataLoader stacks these windows into batches.
        history = scaled_features[start : start + self.history_seconds]
        future_start = start + self.history_seconds
        future = scaled_positions[future_start + self.forecast_offsets]
        raw_future = segment["raw_positions"][future_start + self.forecast_offsets]
        return (
            torch.from_numpy(history),
            torch.from_numpy(future),
            torch.from_numpy(raw_future),
        )


@dataclass(frozen=True)
class TrainingData:
    """Prepared data and loaders shared by training and validation.

    Training and validation dataframes contain disjoint flight paths. Separate
    scalers are fitted to training input features and output positions, then
    shared with validation and optional held-out data.

    Attributes:
        training_data: Rows belonging to training flight paths.
        validation_data: Rows belonging to held-out validation flight paths.
        heldout_data: Optional rows reserved for final testing.
        feature_scaler: Scaler fitted on input features in ``training_data``.
        position_scaler: Scaler fitted on output positions in ``training_data``.
        training_set: Window dataset created from the training paths.
        validation_set: Window dataset created from the validation paths.
        heldout_set: Optional windows dataset created from held-out paths.
        training_loader: Shuffled batches used for gradient updates.
        validation_loader: Ordered batches used for validation.
        heldout_loader: Optional ordered batches used for final testing.
    """

    training_data: pd.DataFrame
    validation_data: pd.DataFrame
    heldout_data: pd.DataFrame | None
    feature_scaler: StandardScaler
    position_scaler: StandardScaler
    training_set: PositionWindows
    validation_set: PositionWindows
    heldout_set: PositionWindows | None
    training_loader: DataLoader
    validation_loader: DataLoader
    heldout_loader: DataLoader | None


def load_data(
    path: Path,
    feature_columns: list[str],
    position_columns: list[str],
) -> pd.DataFrame:
    """Read CSV rows containing usable model features and output positions.

    The CSV must contain ``time``, ``flight_path_id``, and every requested
    feature and position column. Timestamps are parsed as UTC. Rows with an
    invalid timestamp, missing path identifier, or missing requested
    feature/position value are dropped without a warning. Dropped rows can
    create gaps that prevent a continuous window from being constructed.

    Args:
        path: CSV file containing trajectory observations.
        feature_columns: Ordered model input feature columns to read.
        position_columns: Ordered predicted-position columns to read.

    Returns:
        A dataframe sorted by flight path and timestamp, with a reset index.

    Raises:
        ValueError: If any requested column is absent from the CSV.
        OSError: If the CSV cannot be read.
    """
    # Read the union so columns used as inputs and prediction targets are present.
    model_columns = list(dict.fromkeys([*feature_columns, *position_columns]))
    data = pd.read_csv(
        path,
        usecols=["time", "flight_path_id", *model_columns],
    )
    # Normalize timestamps, remove incomplete observations, and order each path.
    data["time"] = pd.to_datetime(data["time"], utc=True, errors="coerce")
    data = data.dropna(subset=["time", "flight_path_id", *model_columns])
    return data.sort_values(["flight_path_id", "time"], kind="stable").reset_index(
        drop=True
    )


def split_paths(
    data: pd.DataFrame,
    validation_fraction: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split observations by flight path into training and validation frames.

    Args:
        data: Observations containing a ``flight_path_id`` column.
        validation_fraction: Fraction of flight paths assigned to validation.
        random_seed: Seed used to make the group split repeatable.

    Returns:
        Copies of the training and validation rows, in that order.

    Raises:
        ValueError: If fewer than two distinct flight paths are available.
    """
    if data["flight_path_id"].nunique() < 2:
        raise ValueError("At least two flight paths are required.")

    # Split by path ID so observations from one flight cannot leak between sets.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=random_seed,
    )
    training_indices, validation_indices = next(
        splitter.split(data, groups=data["flight_path_id"])
    )
    return (
        data.iloc[training_indices].copy(),
        data.iloc[validation_indices].copy(),
    )


def create_data_loaders(config: TrainingConfig) -> TrainingData:
    """Prepare path-disjoint training and validation data and optional held-out data.

    Separate feature and position scalers are fitted only on training paths
    and then used for validation and held-out data. Training batches are
    shuffled and can overlap; validation and held-out forecast targets do not
    overlap and their batches retain dataset order.

    Args:
        config: Validated paths, column names, window settings, batch size,
            validation fraction, and random seed.

    Returns:
        A ``TrainingData`` object containing the split frames, fitted scalers,
        datasets, and DataLoaders. Held-out fields are ``None`` if no held-out
        path is supplied.

    Raises:
        ValueError: If a required column is missing from either CSV, the input
            has too few flight paths, forecast timing is invalid, or a requested
            split has no sufficiently long continuous run.
        OSError: If an input CSV cannot be read.
    """
    data = load_data(config.input_path, config.feature_columns, config.position_columns)
    training_data, validation_data = split_paths(
        data, config.validation_fraction, config.random_seed
    )
    # Fit only on training paths so validation and test data cannot leak into
    # the normalization statistics.
    feature_scaler = fit_scaler(
        training_data[config.feature_columns].to_numpy(dtype=np.float32)
    )
    position_scaler = fit_scaler(
        training_data[config.position_columns].to_numpy(dtype=np.float32)
    )
    training_set = PositionWindows(
        training_data,
        feature_scaler,
        position_scaler,
        config,
        allow_overlap=True,
    )
    validation_set = PositionWindows(
        validation_data,
        feature_scaler,
        position_scaler,
        config,
        allow_overlap=False,
    )
    heldout_data = None
    heldout_set = None
    heldout_loader = None
    if config.heldout_path is not None:
        heldout_data = load_data(
            config.heldout_path, config.feature_columns, config.position_columns
        )
        # Reuse training scalers; never fit them on held-out test values.
        heldout_set = PositionWindows(
            heldout_data,
            feature_scaler,
            position_scaler,
            config,
            allow_overlap=False,
        )
        heldout_loader = DataLoader(heldout_set, batch_size=config.batch_size)

    # Shuffle training windows for updates; keep validation deterministic.
    training_loader = DataLoader(
        training_set, batch_size=config.batch_size, shuffle=True
    )
    validation_loader = DataLoader(validation_set, batch_size=config.batch_size)

    return TrainingData(
        training_data=training_data,
        validation_data=validation_data,
        heldout_data=heldout_data,
        feature_scaler=feature_scaler,
        position_scaler=position_scaler,
        training_set=training_set,
        validation_set=validation_set,
        heldout_set=heldout_set,
        training_loader=training_loader,
        validation_loader=validation_loader,
        heldout_loader=heldout_loader,
    )
