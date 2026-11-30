"""Validated configuration for trajectory model training."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing_extensions import Self
import yaml

ROOT_DIR = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "train_lstm.yaml"
DEFAULT_INPUT = (
    ROOT_DIR
    / "out"
    / "ml"
    / "data"
    / "processed"
    / ("adsb_trajectory_data_cleaned_strict_interpolated.csv")
)
DEFAULT_OUTPUT = ROOT_DIR / "out" / "ml" / "models" / "aircraft_lstm.pt"
DEFAULT_HELDOUT_INPUT = (
    ROOT_DIR
    / "out"
    / "ml"
    / "data"
    / "processed"
    / ("held_out_adsb_trajectory_data_cleaned.csv")
)


def project_path(path: Path) -> Path:
    """Resolve a path relative to the project root.

    Args:
        path: Absolute path or path relative to the project root.

    Returns:
        Resolved absolute path; the target need not exist.
    """
    return (ROOT_DIR / path).resolve()


class TrainingConfig(BaseModel):
    """Validated paths, architecture, and hyperparameters for a training run.

    Relative paths are resolved from the project root. A ``None`` held-out
    path disables final held-out evaluation. The built-in window defaults are
    120 seconds of one-second history and a 120-second forecast at one-second
    intervals. Omitted column settings use their defaults. Configured feature
    names must be nonempty and unique; position columns must be
    ``[lat, lon, geoaltitude]`` in that order. The CSVs must contain all
    configured columns.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    input_path: Path = DEFAULT_INPUT
    output_path: Path = DEFAULT_OUTPUT
    heldout_path: Path | None = DEFAULT_HELDOUT_INPUT
    feature_columns: list[str] = ["lat", "lon", "geoaltitude", "velocity", "heading"]
    position_columns: list[str] = ["lat", "lon", "geoaltitude"]
    history_seconds: int = Field(default=120, gt=0, strict=True)
    forecast_horizon_seconds: int = Field(default=120, gt=0, strict=True)
    forecast_interval_seconds: int = Field(default=1, gt=0, strict=True)
    hidden_size: int = Field(default=32, gt=0, strict=True)
    num_layers: int = Field(default=1, gt=0, strict=True)
    batch_size: int = Field(default=32, gt=0, strict=True)
    epochs: int = Field(default=5, gt=0, strict=True)
    learning_rate: float = Field(default=0.001, gt=0, strict=True, allow_inf_nan=False)
    validation_fraction: float = Field(
        default=0.2, gt=0, lt=1, strict=True, allow_inf_nan=False
    )
    random_seed: int = Field(default=42, ge=0, le=2**32 - 1, strict=True)
    optimizer: Literal["Adam", "AdamW", "SGD"] = "Adam"
    loss_function: Literal["L1Loss", "MSELoss", "SmoothL1Loss"] = "L1Loss"

    @field_validator("input_path", "output_path", "heldout_path", mode="before")
    @classmethod
    def resolve_path(cls, value: object) -> Path | None:
        """Resolve a configured path before field validation.

        Args:
            value: Path string, ``Path``, or ``None`` for an optional field.

        Returns:
            An absolute project-root-resolved path, or ``None``.

        Raises:
            ValueError: If the value is not a non-empty path or ``None``.
        """
        if value is None:
            return None
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("Must be a non-empty path.")
        return project_path(Path(value))

    @field_validator("feature_columns", "position_columns")
    @classmethod
    def validate_columns(cls, columns: list[str]) -> list[str]:
        """Check that configured column names are non-empty and unique.

        Args:
            columns: Ordered feature or position column names.

        Returns:
            The validated column list in its original order.

        Raises:
            ValueError: If the list is empty or contains blank or duplicate names.
        """
        if not columns or any(not column.strip() for column in columns):
            raise ValueError("Must contain non-empty column names.")
        if len(set(columns)) != len(columns):
            raise ValueError("Column names must be unique.")
        return columns

    @field_validator("position_columns")
    @classmethod
    def validate_positions(cls, columns: list[str]) -> list[str]:
        """Require the coordinate order used by displacement metrics.

        Args:
            columns: Ordered output position column names.

        Returns:
            The validated latitude, longitude, and altitude column names.

        Raises:
            ValueError: If the required names or their order differ.
        """
        if columns != ["lat", "lon", "geoaltitude"]:
            raise ValueError(
                "Must be [lat, lon, geoaltitude] for displacement metrics."
            )
        return columns

    @model_validator(mode="after")
    def validate_horizon(self) -> Self:
        """Check that the forecast horizon contains whole output intervals.

        Returns:
            The validated configuration.

        Raises:
            ValueError: If the horizon is not divisible by the interval.
        """
        if self.forecast_horizon_seconds % self.forecast_interval_seconds:
            raise ValueError("Forecast horizon must be divisible by the interval.")
        return self

    @property
    def forecast_mode(self) -> str:
        """Return the checkpoint mode identifier derived from forecast timing."""
        return (
            f"direct_{self.forecast_horizon_seconds}_seconds_every_"
            f"{self.forecast_interval_seconds}_seconds"
        )

    @classmethod
    def from_yaml(cls, path: Path) -> Self | list[Self]:
        """Load one configuration or a list of configurations from YAML.

        Args:
            path: Absolute file path or path relative to the project root.

        Returns:
            A validated configuration or list of configurations. Each uses
            defaults for its omitted fields.

        Raises:
            OSError: If the configuration file cannot be read.
            yaml.YAMLError: If the file contains invalid YAML.
            ValueError: If the document is not a mapping or non-empty list of
                mappings, any configuration values fail validation, or multiple
                configurations use the same checkpoint output path.
        """
        with project_path(path).open(encoding="utf-8") as config_file:
            values = yaml.safe_load(config_file)
        if isinstance(values, list):
            if not values:
                raise ValueError("The training configuration list must not be empty.")
            if not all(
                isinstance(item, dict) and all(isinstance(k, str) for k in item)
                for item in values
            ):
                raise ValueError(
                    "Each training configuration must be a mapping with string keys."
                )
            configs = [cls.model_validate(item) for item in values]
            paths: dict[Path, int] = {}
            for index, config in enumerate(configs, start=1):
                if config.output_path in paths:
                    raise ValueError(
                        f"Training configurations {paths[config.output_path]} and "
                        f"{index} use the same output_path: {config.output_path}. "
                        "Each configuration must have a unique output_path."
                    )
                paths[config.output_path] = index
            return configs
        if not isinstance(values, dict) or not all(isinstance(k, str) for k in values):
            raise ValueError(
                "The training YAML config must be a mapping or a list of mappings "
                "with string keys."
            )
        return cls.model_validate(values)
