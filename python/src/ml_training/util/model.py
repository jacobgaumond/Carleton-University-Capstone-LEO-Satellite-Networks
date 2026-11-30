"""LSTM architecture for direct aircraft trajectory forecasts."""

import torch
from torch import nn


class TrajectoryLSTM(nn.Module):
    """Map a history sequence to all positions in a future trajectory.

    The LSTM summarizes the input sequence using its final output. A linear
    layer maps that summary directly to the configured forecast horizon.

    Attributes:
        feature_columns: Ordered input feature names.
        position_columns: Ordered output position names.
        forecast_horizon_seconds: Total time covered by the forecast.
        forecast_interval_seconds: Seconds between predicted positions.
        forecast_steps: Number of positions predicted in the horizon.
        lstm: Recurrent layer that encodes the input history.
        output: Linear layer that produces the flattened future trajectory.
    """

    def __init__(
        self,
        feature_columns: list[str],
        position_columns: list[str],
        forecast_horizon_seconds: int,
        forecast_interval_seconds: int,
        hidden_size: int,
        num_layers: int = 1,
    ) -> None:
        """Initialize the model architecture.

        Args:
            feature_columns: Ordered input features represented in each row.
            position_columns: Ordered output position columns to predict.
            forecast_horizon_seconds: Total future duration represented.
            forecast_interval_seconds: Seconds between predicted positions.
            hidden_size: Number of features in the LSTM's hidden state.
            num_layers: Number of stacked LSTM layers.

        Raises:
            ValueError: If the forecast durations are not positive or the
                horizon is not divisible by the interval.
        """
        super().__init__()
        if forecast_horizon_seconds <= 0 or forecast_interval_seconds <= 0:
            raise ValueError("Forecast horizon and interval must be positive.")
        if forecast_horizon_seconds % forecast_interval_seconds != 0:
            raise ValueError(
                "Forecast horizon must be divisible by the forecast interval."
            )

        self.feature_columns = feature_columns
        self.position_columns = position_columns
        self.forecast_horizon_seconds = forecast_horizon_seconds
        self.forecast_interval_seconds = forecast_interval_seconds
        self.forecast_steps = forecast_horizon_seconds // forecast_interval_seconds
        # batch_first keeps LSTM inputs and outputs shaped [batch, time, features].
        self.lstm = nn.LSTM(
            input_size=len(feature_columns),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output = nn.Linear(
            hidden_size,
            self.forecast_steps * len(position_columns),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Predict a batch of future sequences from a batch of histories.

        Args:
            history: Standardized tensor shaped
                ``[batch, history_steps, len(feature_columns)]``.

        Returns:
            Standardized predictions shaped
            ``[batch, forecast_steps, len(position_columns)]``, with output
            steps spaced ``forecast_interval_seconds`` apart through the
            configured forecast horizon.

        Notes:
            Each batch item is processed as an independent history window.
            Since no initial hidden/cell state is provided, the LSTM starts
            from zero state; its final state is not carried to later calls.
        """
        sequence, _ = self.lstm(history)
        # The final history output summarizes the sequence; the linear layer
        # predicts the entire forecast horizon directly rather than stepwise.
        forecast = self.output(sequence[:, -1])
        # Restore the flattened linear output to [batch, forecast, features].
        return forecast.reshape(
            history.shape[0],
            self.forecast_steps,
            len(self.position_columns),
        )
