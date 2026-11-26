"""Copy this folder to configs/<experiment_name> and edit the sections below."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.experiment import Experiment, Settings


@dataclass(frozen=True)
class ModelSettings(Settings):
    input_features: int = 4
    hidden_features: int = 16
    learning_rate: float = 0.001


SETTINGS = ModelSettings(epochs=10, batch_size=16, patience=5)


def build_loaders(data_dir, settings):
    """Return train, validation and test loaders yielding (inputs, target)."""
    # Replace this small regression dataset with your own data from data_dir.
    # Each sample has a feature vector and one floating-point target.
    generator = torch.Generator().manual_seed(settings.seed)
    inputs = torch.randn(128, settings.input_features, generator=generator)
    targets = inputs.sum(dim=1, keepdim=True)
    dataset = TensorDataset(inputs, targets)

    # This random split suits independent samples. Split time series by time
    # or grouped observations by group before fitting any preprocessing.
    train, validation, test = random_split(dataset, [0.75, 0.125, 0.125], generator=generator)
    return (
        DataLoader(train, batch_size=settings.batch_size, shuffle=True),
        DataLoader(validation, batch_size=settings.batch_size),
        DataLoader(test, batch_size=settings.batch_size),
    )


class Model(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.hidden = nn.Linear(settings.input_features, settings.hidden_features)
        self.output = nn.Linear(settings.hidden_features, 1)

    def forward(self, inputs):
        return self.output(torch.relu(self.hidden(inputs)))


def build_experiment(data_dir, settings):
    train, validation, test = build_loaders(data_dir, settings)
    model = Model(settings).to(settings.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)

    # Choose a loss and optional metrics that return scalar batch means.
    return Experiment(
        model=model,
        train=train,
        validation=validation,
        test=test,
        loss=nn.MSELoss(),
        optimizer=optimizer,
        metrics={"mae": nn.L1Loss()},
    )
