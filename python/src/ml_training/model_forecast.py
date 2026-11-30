"""Save and load checkpoints and forecast from recent trajectory positions.

The model architecture is defined in ``ml_training.util.model`` and is supplied
to the checkpoint loader as an initialized PyTorch module.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

if __package__:
    from .util.scaling import scale_values, scaler_parameters, unscale_values
else:
    from util.scaling import scale_values, scaler_parameters, unscale_values

if TYPE_CHECKING:
    from sklearn.preprocessing import StandardScaler

    from .util.save_training_results import EpochTrainingResult
    from .util.training_config import TrainingConfig


def save_best_model(
    model: nn.Module,
    best_model_state: dict[str, torch.Tensor],
    feature_scaler: StandardScaler,
    position_scaler: StandardScaler,
    best_epoch: EpochTrainingResult,
    config: TrainingConfig,
) -> None:
    """Restore and save the best checkpoint with its scaling metadata.

    Args:
        model: Model to restore to the selected weights in place.
        best_model_state: Selected model parameters, stored on the CPU.
        feature_scaler: Fitted input-feature scaler.
        position_scaler: Fitted output-position scaler.
        best_epoch: Results for the validation-selected epoch.
        config: Configuration containing the output path and model settings.

    Raises:
        RuntimeError: If the required scaler statistics are unavailable.
        OSError: If the checkpoint directory or file cannot be written.
    """
    feature_mean, feature_scale = scaler_parameters(feature_scaler)
    position_mean, position_scale = scaler_parameters(position_scaler)

    model.load_state_dict(best_model_state)
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_model_state,
            "feature_mean": feature_mean.tolist(),
            "feature_scale": feature_scale.tolist(),
            "position_mean": position_mean.tolist(),
            "position_scale": position_scale.tolist(),
            "feature_columns": config.feature_columns,
            "position_columns": config.position_columns,
            "history_seconds": config.history_seconds,
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "best_epoch": best_epoch.epoch,
            "best_validation_score_m": (
                best_epoch.displacement_metrics.selection_score_m
            ),
            "best_validation_metrics": asdict(best_epoch.displacement_metrics),
            "forecast_horizon_seconds": config.forecast_horizon_seconds,
            "forecast_interval_seconds": config.forecast_interval_seconds,
            "forecast_steps": (
                config.forecast_horizon_seconds // config.forecast_interval_seconds
            ),
            "forecast_mode": config.forecast_mode,
        },
        config.output_path,
    )
    print(
        f"Saved best model to {config.output_path} "
        f"(epoch {best_epoch.epoch}, "
        f"score={best_epoch.displacement_metrics.selection_score_m:.1f} m)"
    )


def load_model(
    path: Path,
    model: nn.Module,
    forecast_mode: str,
) -> tuple[nn.Module, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a checkpoint and its input-feature and output-position scalers.

    Args:
        path: Path to the serialized training checkpoint.
        model: Initialized architecture matching the checkpoint's state dict.
        forecast_mode: Expected checkpoint mode identifier.

    Returns:
        An evaluation-mode model, feature means/scales, and position
        means/scales, each represented by one-dimensional arrays.

    Raises:
        ValueError: If the checkpoint's forecast mode does not match the
            requested mode or required scaling values are missing.

    Notes:
        New checkpoints include ``history_seconds``, ``hidden_size``, and
        ``num_layers`` alongside feature, position, and forecast metadata.
        Older checkpoints without these fields remain compatible; their LSTM
        has one layer.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("forecast_mode") != forecast_mode:
        raise ValueError(
            f"Checkpoint forecast mode must be {forecast_mode!r}. "
            "Train a compatible model to create a matching checkpoint."
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    # Older checkpoints used one scaler for both inputs and predicted positions.
    feature_mean = checkpoint.get("feature_mean", checkpoint.get("mean"))
    feature_scale = checkpoint.get("feature_scale", checkpoint.get("scale"))
    position_mean = checkpoint.get("position_mean", checkpoint.get("mean"))
    position_scale = checkpoint.get("position_scale", checkpoint.get("scale"))
    if any(
        values is None
        for values in (feature_mean, feature_scale, position_mean, position_scale)
    ):
        raise ValueError("Checkpoint is missing input or output scaling values.")

    return (
        model,
        np.asarray(feature_mean, dtype=np.float32),
        np.asarray(feature_scale, dtype=np.float32),
        np.asarray(position_mean, dtype=np.float32),
        np.asarray(position_scale, dtype=np.float32),
    )


def forecast(
    model: nn.Module,
    recent_features: np.ndarray,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    position_mean: np.ndarray,
    position_scale: np.ndarray,
    feature_columns: list[str],
    position_columns: list[str],
    history_seconds: int,
) -> np.ndarray:
    """Forecast positions from recent rows of model input features.

    Input features are standardized with their training statistics before
    inference. Predicted positions are converted back using output statistics.

    Args:
        model: Loaded trajectory model with a ``forward`` method accepting a
            batched history tensor.
        recent_features: Unscaled inputs shaped
            ``[history_seconds, len(feature_columns)]``.
        feature_mean: Training mean for each input feature.
        feature_scale: Training scale for each input feature.
        position_mean: Training mean for each output position.
        position_scale: Training scale for each output position.
        feature_columns: Ordered input feature names.
        position_columns: Ordered output position names.
        history_seconds: Required number of recent observations.

    Returns:
        Unscaled future positions shaped
        ``[forecast_steps, len(position_columns)]``, where ``forecast_steps``
        is the model's configured output count. Rows follow the model's
        configured forecast interval; timestamps are not included.

    Raises:
        ValueError: If the input or the model output has an unexpected shape.
    """
    if recent_features.shape != (history_seconds, len(feature_columns)):
        raise ValueError(
            f"Expected {history_seconds} recent feature rows with columns "
            f"{feature_columns}."
        )

    device = next(model.parameters()).device
    # Match the feature normalization used during training.
    history = torch.tensor(
        scale_values(recent_features, feature_mean, feature_scale),
        dtype=torch.float32,
        device=device,
    )
    model.eval()
    with torch.no_grad():
        # Add a batch dimension for inference, then remove it from the result.
        scaled_predictions = model(history.unsqueeze(0))[0].cpu().numpy()
    if scaled_predictions.ndim != 2 or scaled_predictions.shape[1] != len(
        position_columns
    ):
        raise ValueError(
            "Model output does not match the configured position columns "
            f"{position_columns}."
        )
    return unscale_values(scaled_predictions, position_mean, position_scale)
