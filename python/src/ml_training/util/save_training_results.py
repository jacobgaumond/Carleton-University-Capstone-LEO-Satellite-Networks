"""Represent and save training-run results as timestamped JSON."""

from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

from .training_config import TrainingConfig
from .validation import ForecastMetrics

OUTPUT_DIRECTORY = (
    Path(__file__).resolve().parents[4] / "out" / "ml" / "training_results"
)
EST = timezone(timedelta(hours=-5), "EST")


def _round_float_values(value: object) -> object:
    """Recursively round report floats to four decimal places.

    Args:
        value: Report value, optionally containing dictionaries, lists, or tuples.

    Returns:
        The value with nested floats rounded; tuples are converted to lists.
    """
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {key: _round_float_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_float_values(item) for item in value]
    return value


@dataclass(frozen=True)
class EpochTrainingResult:
    """Losses and actual-distance metrics collected for one epoch.

    ``validation_forecast_count`` counts forecasts used for both validation loss and
    displacement metrics.
    """

    epoch: int
    training_loss_standardized: float
    validation_loss_standardized: float
    validation_forecast_count: int
    displacement_metrics: ForecastMetrics


@dataclass(frozen=True)
class TrainingResults:
    """Configuration, environment, and measured outcomes for a training run.

    ``config`` contains the validated settings used for the run, including
    defaults. ``best_epoch`` contains the complete per-epoch losses and
    displacement metrics for the selected epoch. ``report_created_at_est``
    is populated in the JSON report when it is saved. Window counts represent
    history-to-forecast pairs; validation and held-out targets do not overlap.
    """

    config: TrainingConfig
    heldout_forecast_count: int | None
    heldout_loss_standardized: float | None
    heldout_displacement_metrics: ForecastMetrics | None
    started_at_est: str
    completed_at_est: str
    duration_seconds: float
    python_version: str
    pytorch_version: str
    pytorch_cuda_version: str | None
    device: str
    device_name: str | None
    model_class: str
    epochs_completed: int
    forecast_mode: str
    training_flight_paths: int
    validation_flight_paths: int
    training_windows: int
    validation_forecast_count: int
    best_epoch: EpochTrainingResult
    epoch_history: tuple[EpochTrainingResult, ...]
    report_created_at_est: str | None = field(default=None, init=False)


def save_training_results(results: TrainingResults) -> Path:
    """Write results to ``training_results_<checkpoint>_<EST timestamp>.json``.

    The filename timestamp uses EST (UTC-5) and is truncated to the second.
    JSON fields follow the declaration order of ``TrainingResults`` and its
    nested dataclasses. Configuration paths are serialized as resolved paths,
    and configuration floats are not rounded.

    Args:
        results: Typed configuration, environment, best-epoch results, and
            per-epoch history to persist.

    Returns:
        The path to the written JSON report.

    Raises:
        OSError: If the report cannot be created or written.
    """
    saved_at = datetime.now(EST)
    timestamp = saved_at.strftime("%Y-%m-%d_%H-%M-%S_EST")
    filename = f"training_results_{results.config.output_path.stem}_{timestamp}"
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    report_data: dict[str, object] = {
        key: (
            results.config.model_dump(mode="json")
            if key == "config"
            else _round_float_values(value)
        )
        for key, value in asdict(results).items()
    }
    report_data["report_created_at_est"] = saved_at.isoformat()
    ordered_report = {item.name: report_data[item.name] for item in fields(results)}
    results_path = OUTPUT_DIRECTORY / f"{filename}.json"
    with results_path.open("w", encoding="utf-8") as results_file:
        json.dump(ordered_report, results_file, indent=2)
        results_file.write("\n")
    return results_path
