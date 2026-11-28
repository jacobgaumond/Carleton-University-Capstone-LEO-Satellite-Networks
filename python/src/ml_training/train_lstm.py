"""Train an LSTM to predict future aircraft positions.

With the built-in settings, the model uses 120 seconds of history to predict
120 future one-second positions directly. A YAML configuration can change
the history, forecast horizon, and prediction interval.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
from time import perf_counter, time

import torch
from torch import nn

# Support both `python -m ml_training.train_lstm` and direct script execution.
if __package__:
    from .model_forecast import save_best_model
    from .util.data_loader import TrainingData, create_data_loaders
    from .util.device import get_device
    from .util.model import TrajectoryLSTM
    from .util.training_config import DEFAULT_CONFIG_PATH, TrainingConfig
    from .util.save_training_results import (
        EpochTrainingResult,
        TrainingResults,
        save_training_results,
    )
    from .util.validation import (
        EvaluationResult,
        evaluate_forecasts,
    )
else:
    from model_forecast import save_best_model
    from util.data_loader import TrainingData, create_data_loaders
    from util.device import get_device
    from util.model import TrajectoryLSTM
    from util.training_config import DEFAULT_CONFIG_PATH, TrainingConfig
    from util.save_training_results import (
        EpochTrainingResult,
        TrainingResults,
        save_training_results,
    )
    from util.validation import (
        EvaluationResult,
        evaluate_forecasts,
    )


def train_one_epoch(
    model: nn.Module,
    prepared_data: TrainingData,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: TrainingConfig,
    epoch: int,
) -> EpochTrainingResult:
    """Train one epoch and evaluate loss and displacement on validation data.

    Args:
        model: Model whose parameters are updated in place.
        prepared_data: Training and validation datasets, loaders, and scalers.
        loss_function: Loss computed on standardized positions.
        optimizer: Optimizer used for each training batch.
        device: Device on which to run training and validation.
        config: Training configuration, including ordered position columns.
        epoch: One-based epoch number to include in the result.

    Returns:
        Training loss and validation loss and displacement metrics for the epoch.

    Raises:
        ValueError: If the training loader yields no examples or validation
            cannot evaluate the supplied loader and dataset.
    """
    model.train()
    total_loss = 0.0
    example_count = 0
    total_batches = len(prepared_data.training_loader)
    progress_width = 30
    start = time()

    for batch_index, (histories, targets) in enumerate(
        prepared_data.training_loader, start=1
    ):
        histories, targets = histories.to(device), targets.to(device)
        # Clear prior gradients before calculating this batch's update.
        optimizer.zero_grad()
        loss = loss_function(model(histories), targets)
        loss.backward()
        optimizer.step()

        # Weight batch means by their example counts for an epoch-wide mean.
        batch_size = len(histories)
        total_loss += loss.item() * batch_size
        example_count += batch_size

        if batch_index % 1000 == 0:  # Print progress every 1000 batches
            completed_width = int(progress_width * batch_index / total_batches)
            progress_bar = "=" * completed_width + " " * (
                progress_width - completed_width
            )
            current_loss = total_loss / example_count
            progress_per_s = batch_index / (time() - start)
            eta_s = (
                (total_batches - batch_index) / progress_per_s
                if progress_per_s > 0
                else 0
            )
            print(
                f"\rTraining [{progress_bar}] {batch_index}/{total_batches} "
                f"{type(loss_function).__name__}: {current_loss:.4f}, "
                f"ETA: {eta_s:.0f} s    ",
                # Whitespace clears trailing characters from the previous update.
                end="",
                flush=True,
            )

    if example_count == 0:
        raise ValueError("Training loader produced no examples for this epoch.")

    print()
    training_loss = total_loss / example_count

    validation = evaluate_forecasts(
        model,
        prepared_data.validation_loader,
        prepared_data.validation_set,
        loss_function,
        device,
        prepared_data.position_scaler,
        config.position_columns,
    )
    return EpochTrainingResult(
        epoch=epoch,
        training_loss_standardized=training_loss,
        validation_loss_standardized=validation.loss,
        validation_forecast_count=validation.forecast_count,
        displacement_metrics=validation.displacement_metrics,
    )


def print_epoch_result(
    result: EpochTrainingResult,
    config: TrainingConfig,
    loss_name: str,
) -> None:
    """Print training loss and validation displacement metrics for one epoch.

    Args:
        result: Losses and displacement metrics for the epoch.
        config: Configuration containing the epoch count and forecast timing.
        loss_name: Display name of the loss function.
    """
    metrics = result.displacement_metrics
    print(
        f"\n\nEpoch {result.epoch}/{config.epochs}: "
        f"training standardized {loss_name}="
        f"{result.training_loss_standardized:.4f}, "
        f"direct {config.forecast_horizon_seconds}-second validation "
        f"standardized {loss_name}={result.validation_loss_standardized:.4f}"
    )
    print(
        f"  Mean over {config.forecast_horizon_seconds // config.forecast_interval_seconds} "
        f"forecast points sampled every {config.forecast_interval_seconds} seconds "
        f"({result.validation_forecast_count} forecasts): "
        f"horizontal RMSE={metrics.mean_horizontal_rmse_m:.1f} m, "
        f"vertical RMSE={metrics.mean_vertical_rmse_m:.1f} m "
        f"(east={metrics.mean_east_rmse_m:.1f} m, "
        f"north={metrics.mean_north_rmse_m:.1f} m)"
    )
    print(
        f"  At {config.forecast_horizon_seconds} seconds: "
        f"horizontal RMSE={metrics.final_horizontal_rmse_m:.1f} m, "
        f"vertical RMSE={metrics.final_vertical_rmse_m:.1f} m "
        f"(east={metrics.final_east_rmse_m:.1f} m, "
        f"north={metrics.final_north_rmse_m:.1f} m)"
    )
    print(
        "  Selection score (mean of average horizontal and vertical "
        f"RMSE): {metrics.selection_score_m:.1f} m"
    )


def train_epochs(
    model: nn.Module,
    prepared_data: TrainingData,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: TrainingConfig,
) -> tuple[EpochTrainingResult, dict[str, torch.Tensor], list[EpochTrainingResult]]:
    """Train all epochs and retain the best validation-selected weights.

    The best epoch minimizes the mean of horizon-wide horizontal and vertical
    displacement RMSE. The returned state is cloned to CPU and does not change
    when subsequent epochs update the model.

    Args:
        model: Model to train in place.
        prepared_data: Training and validation datasets, loaders, and scalers.
        loss_function: Loss computed on standardized positions.
        optimizer: Optimizer used to update the model.
        device: Device on which to run the model.
        config: Training configuration, including the number of epochs.

    Returns:
        The best epoch result, its model state, and the complete epoch history.

    Raises:
        RuntimeError: If no best model checkpoint is produced.
        ValueError: If training or validation cannot produce valid results.
    """
    best_epoch: EpochTrainingResult | None = None
    best_model_state: dict[str, torch.Tensor] | None = None
    epoch_history: list[EpochTrainingResult] = []

    for epoch in range(config.epochs):
        epoch_result = train_one_epoch(
            model,
            prepared_data,
            loss_function,
            optimizer,
            device,
            config,
            epoch + 1,
        )
        epoch_history.append(epoch_result)
        print_epoch_result(
            epoch_result,
            config,
            type(loss_function).__name__,
        )

        # Keep the epoch with the lowest average horizontal/vertical RMSE score.
        if (
            best_epoch is None
            or epoch_result.displacement_metrics.selection_score_m
            < best_epoch.displacement_metrics.selection_score_m
        ):
            best_epoch = epoch_result
            # Clone to CPU so later optimizer updates cannot alter this snapshot.
            best_model_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_model_state is None or best_epoch is None:
        raise RuntimeError("Training did not produce a best model checkpoint.")

    return best_epoch, best_model_state, epoch_history


def evaluate_heldout(
    model: nn.Module,
    prepared_data: TrainingData,
    loss_function: nn.Module,
    device: torch.device,
    config: TrainingConfig,
) -> EvaluationResult | None:
    """Evaluate the selected model on the optional held-out dataset.

    Args:
        model: Model already restored to the selected epoch's weights.
        prepared_data: Prepared data containing the optional held-out split.
        loss_function: Loss computed on standardized positions.
        device: Device on which to run inference.
        config: Training configuration containing the position columns.

    Returns:
        Held-out loss and displacement results, or ``None`` if no held-out
        loader was prepared.

    Raises:
        RuntimeError: If a held-out loader exists without its dataset or data.
        ValueError: If the held-out loader cannot be evaluated.
    """
    if prepared_data.heldout_loader is None:
        return None
    if prepared_data.heldout_data is None or prepared_data.heldout_set is None:
        raise RuntimeError("Held-out loader is missing its source data or dataset.")

    result = evaluate_forecasts(
        model,
        prepared_data.heldout_loader,
        prepared_data.heldout_set,
        loss_function,
        device,
        prepared_data.position_scaler,
        config.position_columns,
    )
    print(
        f"Held-out test: standardized {type(loss_function).__name__}="
        f"{result.loss:.4f}, "
        f"selection score={result.displacement_metrics.selection_score_m:.1f} m "
        f"({result.forecast_count} forecasts)"
    )
    return result


def save_run_results(
    config: TrainingConfig,
    prepared_data: TrainingData,
    model: nn.Module,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    run_started_at: datetime,
    run_started: float,
    best_epoch: EpochTrainingResult,
    epoch_history: list[EpochTrainingResult],
    heldout_result: EvaluationResult | None,
) -> None:
    """Collect and save the training run report.

    Args:
        config: Configuration used for the run.
        prepared_data: Prepared datasets and source flight paths.
        model: Trained model, restored to the selected epoch.
        loss_function: Loss used for training and evaluation.
        optimizer: Optimizer used during training.
        device: Device on which training ran.
        run_started_at: UTC wall-clock time when the run started.
        run_started: ``perf_counter`` value captured when the run started.
        best_epoch: Validation-selected epoch and its metrics.
        epoch_history: Results in training order for every completed epoch.
        heldout_result: Held-out evaluation, or ``None`` when not requested.

    Raises:
        OSError: If the JSON report cannot be created or written.
    """
    run_completed_at = datetime.now(timezone.utc)
    results = TrainingResults(
        input_file=config.input_path.resolve(),
        model_checkpoint=config.output_path.resolve(),
        heldout_input_file=(
            config.heldout_path.resolve() if config.heldout_path is not None else None
        ),
        heldout_examples=heldout_result.examples if heldout_result else None,
        heldout_forecast_count=(
            heldout_result.forecast_count if heldout_result else None
        ),
        heldout_loss_standardized=heldout_result.loss if heldout_result else None,
        heldout_displacement_metrics=(
            heldout_result.displacement_metrics if heldout_result else None
        ),
        started_at_utc=run_started_at.isoformat(),
        completed_at_utc=run_completed_at.isoformat(),
        duration_seconds=perf_counter() - run_started,
        python_version=platform.python_version(),
        pytorch_version=str(torch.__version__),
        pytorch_cuda_version=torch.version.cuda,
        device=str(device),
        device_name=(
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        model_class=type(model).__name__,
        epochs_requested=config.epochs,
        epochs_completed=len(epoch_history),
        history_seconds=config.history_seconds,
        forecast_seconds=config.forecast_horizon_seconds,
        forecast_interval_seconds=config.forecast_interval_seconds,
        feature_columns=tuple(config.feature_columns),
        position_columns=tuple(config.position_columns),
        hidden_size=config.hidden_size,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        validation_fraction=config.validation_fraction,
        random_seed=config.random_seed,
        forecast_mode=config.forecast_mode,
        optimizer=type(optimizer).__name__,
        loss_function=type(loss_function).__name__,
        training_flight_paths=int(
            prepared_data.training_data["flight_path_id"].nunique()
        ),
        validation_flight_paths=int(
            prepared_data.validation_data["flight_path_id"].nunique()
        ),
        training_examples=len(prepared_data.training_set),
        validation_examples=len(prepared_data.validation_set),
        best_epoch=best_epoch,
        epoch_history=tuple(epoch_history),
    )
    results_path = save_training_results(results)
    print(f"Saved training results to {results_path}")


def train(config: TrainingConfig) -> None:
    """Train, select, and save a model with the supplied configuration.

    The built-in configuration uses 120 one-second history observations and
    predicts 120 future positions at one-second intervals. The supplied
    configuration may specify different window and forecast durations.

    Args:
        config: Validated paths, model settings, and training parameters.

    Raises:
        ValueError: If the input data or evaluation windows are invalid.
        RuntimeError: If scaler statistics or a best checkpoint are unavailable.
        OSError: If an input, checkpoint, or report cannot be accessed.
    """
    run_started_at = datetime.now(timezone.utc)
    run_started = perf_counter()
    torch.manual_seed(config.random_seed)
    prepared_data = create_data_loaders(config)
    feature_scaler = prepared_data.feature_scaler
    position_scaler = prepared_data.position_scaler
    if (
        feature_scaler.mean_ is None
        or feature_scaler.scale_ is None
        or position_scaler.mean_ is None
        or position_scaler.scale_ is None
    ):
        raise RuntimeError("Training scalers are not fitted.")

    device = get_device()
    model = TrajectoryLSTM(
        config.feature_columns,
        config.position_columns,
        config.forecast_horizon_seconds,
        config.forecast_interval_seconds,
        config.hidden_size,
    ).to(device)
    loss_functions: dict[str, type[nn.Module]] = {
        "L1Loss": nn.L1Loss,
        "MSELoss": nn.MSELoss,
        "SmoothL1Loss": nn.SmoothL1Loss,
    }
    loss_function = loss_functions[config.loss_function]()
    optimizer: torch.optim.Optimizer
    if config.optimizer == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    elif config.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate)

    best_epoch, best_model_state, epoch_history = train_epochs(
        model, prepared_data, loss_function, optimizer, device, config
    )
    save_best_model(
        model,
        best_model_state,
        feature_scaler,
        position_scaler,
        best_epoch,
        config,
    )
    heldout_result = evaluate_heldout(
        model, prepared_data, loss_function, device, config
    )
    save_run_results(
        config,
        prepared_data,
        model,
        loss_function,
        optimizer,
        device,
        run_started_at,
        run_started,
        best_epoch,
        epoch_history,
        heldout_result,
    )


def main() -> None:
    """Load CLI configuration and start training.

    Without ``--config``, load ``config/train_lstm.yaml`` from the project root.
    If that file is missing, print a warning and use the built-in settings.
    Relative configuration and data paths are resolved from the project root.

    Raises:
        SystemExit: If argument parsing fails or help is requested.
        ValueError: If the YAML mapping or configuration values are invalid.
        OSError: If an input, configuration, checkpoint, or report is inaccessible.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="YAML training configuration (default: config/train_lstm.yaml).",
    )
    args = parser.parse_args()
    config_path = args.config if args.config is not None else DEFAULT_CONFIG_PATH
    try:
        config = TrainingConfig.from_yaml(config_path)
    except FileNotFoundError:
        print(f"Warning: Training configuration not found: {config_path}", file=sys.stderr)
        if args.config is not None:
            raise
        print("Using built-in training defaults.", file=sys.stderr)
        config = TrainingConfig()
    train(config)


if __name__ == "__main__":
    main()
