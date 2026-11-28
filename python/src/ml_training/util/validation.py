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
        examples: Number of overlapping windows used for standardized loss.
        forecast_count: Number of non-overlapping forecasts used for displacement.
        loss: Mean standardized loss across all evaluated windows.
        displacement_metrics: Horizon-wide and final-step errors in meters.
    """

    examples: int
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
    position_columns: list[str],
) -> EvaluationResult:
    """Evaluate loss on all windows and displacement on non-overlapping targets.

    A single model inference pass is used for both measurements. Loss includes
    every sliding window; displacement uses forecasts spaced by the horizon
    within each continuous run.

    Args:
        model: Model that predicts standardized positions.
        loader: Sequential, complete loader for ``dataset`` with default collation.
        dataset: Window dataset providing histories and raw position targets.
        loss_function: Loss computed on standardized predictions and targets.
        device: Device on which to run model inference.
        position_scaler: Fitted scaler for converting predictions to original units.
        position_columns: Output columns in latitude, longitude, altitude order.

    Returns:
        Example and forecast counts, mean standardized loss, and displacement
        metrics in meters.

    Raises:
        ValueError: If the loader is not sequential and complete, does not
            yield the expected examples, or has no displacement forecasts.
    """
    if (
        loader.dataset is not dataset
        or type(loader.batch_sampler) is not BatchSampler
        or type(loader.batch_sampler.sampler) is not SequentialSampler
        or loader.batch_sampler.sampler.data_source is not dataset
        or loader.batch_sampler.drop_last
        or loader.collate_fn is not default_collate
    ):
        raise ValueError("Evaluation requires a sequential, complete dataset loader.")

    validation_targets = iter(dataset.iter_validation_targets())
    next_target = next(validation_targets, None)
    displacement = _DisplacementAccumulator()
    examples = 0
    total_loss = 0.0
    model.eval()
    with torch.no_grad():
        for histories, targets in loader:
            histories, targets = histories.to(device), targets.to(device)
            predictions = model(histories)
            batch_count = len(histories)
            total_loss += loss_function(predictions, targets).item() * batch_count
            batch_end = examples + batch_count
            selected: list[int] = []
            raw_targets: list[np.ndarray] = []
            while next_target is not None and next_target[0] < batch_end:
                selected.append(next_target[0] - examples)
                raw_targets.append(next_target[1])
                next_target = next(validation_targets, None)
            if selected:
                scaled_predictions = predictions[selected].cpu().numpy()
                predicted_positions = position_scaler.inverse_transform(
                    scaled_predictions.reshape(-1, len(position_columns))
                ).reshape(len(selected), dataset.forecast_steps, len(position_columns))
                displacement.update(predicted_positions, np.stack(raw_targets))
            examples = batch_end

    if examples != len(dataset) or next_target is not None:
        raise ValueError("Evaluation loader did not produce all expected examples.")
    forecast_count, metrics = displacement.result()
    return EvaluationResult(examples, forecast_count, total_loss / examples, metrics)


def evaluate_validation_loss(
    model: nn.Module,
    validation_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    validation_size: int,
) -> float:
    """Calculate the average loss over validation batches.

    The model is put in evaluation mode and gradients are disabled. Batch
    losses are weighted by batch size before the total is divided by the
    number of validation examples.

    Args:
        model: Trained trajectory model to evaluate.
        validation_loader: Batches of standardized histories and targets.
        loss_function: Loss function used during training.
        device: Device on which to run each batch.
        validation_size: Total number of examples in the validation dataset.

    Returns:
        Mean loss per validation example.

    Raises:
        ZeroDivisionError: If ``validation_size`` is zero.
    """
    model.eval()  # Set the model to evaluation mode, which affects layers like dropout and batch normalization.
    validation_loss = 0.0
    with torch.no_grad():  # Disable gradient computation for efficiency since we are only evaluating the model.
        for histories, targets in validation_loader:
            # Move the input data and targets to the specified device (CPU or GPU) for computation.
            histories, targets = histories.to(device), targets.to(device)
            # Compute the loss for the current batch and accumulate it, weighted by the number of examples in the batch.
            validation_loss += loss_function(model(histories), targets).item() * len(
                histories
            )

    # Return the average loss per validation example by dividing the total accumulated loss by the total number of validation examples.
    return validation_loss / validation_size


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

    def result(self) -> tuple[int, ForecastMetrics]:
        """Calculate metrics from the accumulated forecast errors.

        Returns:
            The number of forecasts and their displacement metrics in meters.

        Raises:
            ValueError: If no forecasts have been accumulated.
        """
        if self.forecast_count == 0:
            raise ValueError(
                "No validation examples are available for displacement metrics."
            )
        horizontal = float(np.sqrt(self.horizontal_squared / self.position_count))
        vertical = float(np.sqrt(self.vertical_squared / self.position_count))
        return self.forecast_count, ForecastMetrics(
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


def validate_displacement(
    model: nn.Module,
    validation_set: PositionWindows,
    position_scaler: StandardScaler,
    device: torch.device,
    position_columns: list[str],
    batch_size: int,
) -> tuple[int, ForecastMetrics]:
    """Measure average and final forecast displacement errors in meters.

    Only complete, continuous runs are evaluated. Forecast starts are spaced
    by the dataset's horizon, producing non-overlapping target windows. Each
    forecast contains samples at the configured interval through that horizon.
    Position columns must be ordered as latitude, longitude, and altitude
    because those coordinates are converted separately.

    Args:
        model: Trained model that predicts standardized positions.
        validation_set: Window dataset providing standardized histories and
            raw-coordinate targets for validation.
        position_scaler: Scaler used to transform predicted positions.
        device: Device on which to execute model inference.
        position_columns: Output position columns in latitude/longitude/
            altitude order.
        batch_size: Maximum number of forecast windows evaluated together.

    Returns:
        A pair containing the number of forecasts and their typed metrics.
        The metrics include mean and final-step east, north, horizontal, and
        vertical RMSE values, plus ``selection_score_m`` (the mean of mean
        horizontal and vertical RMSE).

    Raises:
        ValueError: If the batch size is not positive or no forecasts are
            available for displacement metrics.
    """
    displacement = _DisplacementAccumulator()

    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():  # Disable gradient computation for efficiency since we are only evaluating the model.

        for (
            scaled_histories,
            actual_positions,
        ) in validation_set.iter_validation_batches(batch_size):
            batch_count = len(scaled_histories)
            history = torch.tensor(scaled_histories, dtype=torch.float32, device=device)
            scaled_predictions_array = model(history).cpu().numpy()
            predicted_positions = position_scaler.inverse_transform(
                scaled_predictions_array.reshape(-1, len(position_columns))
            ).reshape(
                batch_count,
                validation_set.forecast_steps,
                len(position_columns),
            )

            displacement.update(predicted_positions, actual_positions)

    return displacement.result()
