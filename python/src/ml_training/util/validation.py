"""Evaluate trajectory forecasts using scaled loss and displacement metrics.

Validation never updates model parameters. Forecast displacement metrics are
computed in meters after predictions are converted back to the original
latitude, longitude, and altitude units.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    SequentialSampler,
    default_collate,
)

from .data_loader import PositionWindows
from .scaling import scaler_parameters, unscale_values

EARTH_RADIUS_METERS = 6_371_000


@dataclass(frozen=True)
class ForecastMetrics:
    """Mean-horizon and final-step displacement RMSE values in meters."""

    mean_horizontal_rmse_m: float
    mean_vertical_rmse_m: float
    mean_east_rmse_m: float
    mean_north_rmse_m: float
    final_horizontal_rmse_m: float
    final_vertical_rmse_m: float
    final_east_rmse_m: float
    final_north_rmse_m: float
    selection_score_m: float


@dataclass(frozen=True)
class EvaluationResult:
    """Loss and displacement measurements for an evaluated dataset.

    Attributes:
        forecast_count: Number of forecasts used for both loss and displacement.
        loss: Mean standardized loss across those forecasts.
        displacement_metrics: Horizon-wide and final-step errors in meters.
    """

    forecast_count: int
    loss: float
    displacement_metrics: ForecastMetrics


def evaluate_forecasts(
    model: nn.Module,
    loader: DataLoader,
    dataset: PositionWindows,
    loss_function: nn.Module,
    device: torch.device,
    position_scaler: StandardScaler,
) -> EvaluationResult:
    """Evaluate loss and displacement on the same non-overlapping targets.

    Forecast starts are spaced by the horizon within each continuous run.
    Input histories may overlap. Both measurements use one inference pass.

    Args:
        model: Model that predicts standardized positions.
        loader: Sequential, complete loader for ``dataset`` with default collation.
        dataset: Non-overlapping target windows with raw position targets.
        loss_function: Loss computed on standardized predictions and targets.
        device: Device on which to run model inference.
        position_scaler: Fitted scaler for converting predictions to original units.

    Returns:
        Forecast count, mean standardized loss, and displacement metrics in meters.

    Raises:
        ValueError: If targets overlap, the loader is not sequential and
            complete, or it does not yield the expected windows.
    """
    if (
        dataset.allow_overlap
        or loader.dataset is not dataset
        or type(loader.batch_sampler) is not BatchSampler
        or type(loader.batch_sampler.sampler) is not SequentialSampler
        or loader.batch_sampler.sampler.data_source is not dataset
        or loader.batch_sampler.drop_last
        or loader.collate_fn is not default_collate
    ):
        raise ValueError(
            "Evaluation requires non-overlapping targets and a sequential, "
            "complete dataset loader."
        )

    position_mean, position_scale = scaler_parameters(position_scaler)
    displacement = _DisplacementAccumulator()
    forecast_count = 0
    total_loss = 0.0
    model.eval()
    with torch.no_grad():
        for histories, targets, raw_targets in loader:
            histories, targets = histories.to(device), targets.to(device)
            predictions = model(histories)
            batch_count = len(histories)
            total_loss += loss_function(predictions, targets).item() * batch_count
            predicted_positions = unscale_values(
                predictions.cpu().numpy(), position_mean, position_scale
            )
            displacement.update(predicted_positions, raw_targets.numpy())
            forecast_count += batch_count

    if forecast_count != len(dataset):
        raise ValueError("Evaluation loader did not produce all expected windows.")
    metrics = displacement.result()
    return EvaluationResult(forecast_count, total_loss / forecast_count, metrics)


def calculate_displacement_errors(
    predicted_positions: np.ndarray,
    actual_positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate east, north, and vertical errors for position batches.

    Both inputs are shaped ``[forecasts, forecast_steps, 3]`` with coordinates
    ordered as latitude in degrees, longitude in degrees, and altitude in
    meters.

    Data structure:
        predicted_positions = np.array([
            [[lat1, lon1, alt1], [lat2, lon2, alt2], ...],  # Forecast 1
            [[lat1, lon1, alt1], [lat2, lon2, alt2], ...],  # Forecast 2
            ...
        ])
        actual_positions = np.array([
            [[lat1, lon1, alt1], [lat2, lon2, alt2], ...],  # Forecast 1
            [[lat1, lon1, alt1], [lat2, lon2, alt2], ...],  # Forecast 2
            ...
        ])

    Args:
        predicted_positions: Forecast positions in their original units.
        actual_positions: Corresponding observed positions in the same units.

    Returns:
        East, north, and vertical displacement errors in meters, each shaped
        ``[forecasts, forecast_steps]``.
    """
    predicted_latitude = predicted_positions[:, :, 0]
    actual_latitude = actual_positions[:, :, 0]
    predicted_longitude = predicted_positions[:, :, 1]
    actual_longitude = actual_positions[:, :, 1]
    predicted_altitude = predicted_positions[:, :, 2]
    actual_altitude = actual_positions[:, :, 2]

    # Longitude is cyclic: wrapping the difference into [-180, 180) ensures
    # crossing the antimeridian uses the shorter angular distance.
    longitude_difference = np.deg2rad(
        (predicted_longitude - actual_longitude + 180) % 360 - 180
    )
    # Use the midpoint latitude as a symmetric representative for the local
    # east-west scale; this is an equirectangular approximation, not a geodesic.
    mean_latitude = np.deg2rad((predicted_latitude + actual_latitude) / 2)

    # A longitude degree spans less distance near the poles. The parallel at
    # latitude φ has radius R*cos(φ), so scale the longitude angle by it.
    east_error = EARTH_RADIUS_METERS * np.cos(mean_latitude) * longitude_difference

    # Latitude follows a meridian whose radius is R, so its angular difference
    # converts directly to north-south distance without a cosine adjustment.
    north_error = EARTH_RADIUS_METERS * np.deg2rad(predicted_latitude - actual_latitude)

    # Altitude is already measured in meters; no angular conversion is needed.
    vertical_error = predicted_altitude - actual_altitude
    return east_error, north_error, vertical_error


@dataclass
class _DisplacementAccumulator:
    """Accumulate squared position errors for horizon-wide and final-step RMSE."""

    forecast_count: int = 0
    position_count: int = 0
    east_squared: float = 0.0
    north_squared: float = 0.0
    vertical_squared: float = 0.0
    horizontal_squared: float = 0.0
    final_east_squared: float = 0.0
    final_north_squared: float = 0.0
    final_vertical_squared: float = 0.0
    final_horizontal_squared: float = 0.0

    def update(self, predicted: np.ndarray, actual: np.ndarray) -> None:
        """Accumulate errors from a batch of forecasts.

        Args:
            predicted: Predicted positions shaped ``[forecasts, steps, 3]``.
            actual: Matching observed positions in the same shape. Coordinates
                are latitude and longitude in degrees and altitude in meters.
        """
        east, north, vertical = calculate_displacement_errors(predicted, actual)
        horizontal_squared = np.square(east) + np.square(north)
        self.east_squared += np.square(east).sum()
        self.north_squared += np.square(north).sum()
        self.vertical_squared += np.square(vertical).sum()
        self.horizontal_squared += horizontal_squared.sum()
        self.final_east_squared += np.square(east[:, -1]).sum()
        self.final_north_squared += np.square(north[:, -1]).sum()
        self.final_vertical_squared += np.square(vertical[:, -1]).sum()
        self.final_horizontal_squared += horizontal_squared[:, -1].sum()
        self.forecast_count += len(predicted)
        self.position_count += east.size

    def result(self) -> ForecastMetrics:
        """Calculate metrics from the accumulated forecast errors.

        Returns:
            Displacement metrics in meters.

        Raises:
            ValueError: If no forecasts have been accumulated.
        """
        if self.forecast_count == 0:
            raise ValueError(
                "No evaluation windows are available for displacement metrics."
            )
        horizontal = float(np.sqrt(self.horizontal_squared / self.position_count))
        vertical = float(np.sqrt(self.vertical_squared / self.position_count))
        return ForecastMetrics(
            mean_horizontal_rmse_m=horizontal,
            mean_vertical_rmse_m=vertical,
            mean_east_rmse_m=float(np.sqrt(self.east_squared / self.position_count)),
            mean_north_rmse_m=float(np.sqrt(self.north_squared / self.position_count)),
            final_horizontal_rmse_m=float(
                np.sqrt(self.final_horizontal_squared / self.forecast_count)
            ),
            final_vertical_rmse_m=float(
                np.sqrt(self.final_vertical_squared / self.forecast_count)
            ),
            final_east_rmse_m=float(
                np.sqrt(self.final_east_squared / self.forecast_count)
            ),
            final_north_rmse_m=float(
                np.sqrt(self.final_north_squared / self.forecast_count)
            ),
            selection_score_m=(horizontal + vertical) / 2,
        )
