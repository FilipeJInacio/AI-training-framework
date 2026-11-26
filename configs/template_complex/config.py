"""Forecast one sensor's next values from the recent history of two sensors."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.experiment import Experiment, Settings


@dataclass(frozen=True)
class ModelSettings(Settings):
    samples: int = 2048
    validation_split: float = 0.125
    test_split: float = 0.125
    window: int = 24
    horizon: int = 4
    hidden_features: int = 16
    learning_rate: float = 0.001
    lr_step: int = 5
    lr_factor: float = 0.5


SETTINGS = ModelSettings(epochs=10, batch_size=32, patience=5)


def generate_series(samples, seed):
    # Two noisy sensors measure a shared oscillation with a varying frequency.
    generator = torch.Generator().manual_seed(seed)
    frequency = 0.12 + 0.02 * torch.randn(samples, generator=generator)
    phase = frequency.cumsum(dim=0)
    sensors = torch.stack((20 + 5 * phase.sin(), 100 + 12 * phase.cos()), dim=1)
    noise = torch.randn(sensors.shape, generator=generator)
    return sensors + 0.3 * noise


class ForecastWindows(Dataset):
    def __init__(self, series, window, horizon):
        if min(window, horizon) < 1 or len(series) < window + horizon:
            raise ValueError("Each split needs enough observations for a positive window and horizon")
        self.series = series
        self.window = window
        self.horizon = horizon

    def __len__(self):
        return len(self.series) - self.window - self.horizon + 1

    def __getitem__(self, start):
        # Use both channels as inputs. Predict the next values of channel zero.
        end = start + self.window
        inputs = self.series[start:end]
        targets = self.series[end:end + self.horizon, 0]
        return inputs, targets


def build_loaders(data_dir, settings):
    # Replace this call with reading a [time, channels] array from data_dir.
    series = generate_series(settings.samples, settings.seed)
    train_fraction = 1 - settings.validation_split - settings.test_split
    if not (settings.validation_split > 0 and settings.test_split > 0 and train_fraction > 0):
        raise ValueError("Validation and test fractions must be positive and sum to less than one")
    train_end = int(len(series) * train_fraction)
    validation_end = int(len(series) * (1 - settings.test_split))
    train = series[:train_end]
    validation = series[train_end:validation_end]
    test = series[validation_end:]

    # Fit one z-score per channel using the raw training observations.
    mean = train.mean(dim=0)
    std = train.std(dim=0, unbiased=False)
    scale = torch.where(std == 0, 1.0, std)

    def loader(split, shuffle=False):
        normalized = (split - mean) / scale
        dataset = ForecastWindows(normalized, settings.window, settings.horizon)
        return DataLoader(dataset, batch_size=settings.batch_size, shuffle=shuffle)

    return loader(train, shuffle=True), loader(validation), loader(test)


class Model(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.encoder = nn.GRU(2, settings.hidden_features, batch_first=True)
        self.forecast = nn.Linear(settings.hidden_features, settings.horizon)

    def forward(self, inputs):
        _, hidden = self.encoder(inputs)
        return self.forecast(hidden[-1])


def build_experiment(data_dir, settings):
    train, validation, test = build_loaders(data_dir, settings)
    model = Model(settings).to(settings.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    return Experiment(
        model=model,
        train=train,
        validation=validation,
        test=test,
        loss=nn.MSELoss(),
        optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer, settings.lr_step, settings.lr_factor),
        metrics={"mae": nn.L1Loss(), "mse": nn.MSELoss()},
    )
