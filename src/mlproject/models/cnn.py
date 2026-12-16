"""A simple convolutional network (W6, task Z3; extended with optional BatchNorm and Dropout)."""

from torch import nn


class SimpleCNN(nn.Module):
    """Blocks Conv2d(3x3, padding 1) -> [BatchNorm2d] -> ReLU -> MaxPool2d(2), one per entry of channels,
    then the classifier: Flatten -> Linear(hidden) -> ReLU -> [Dropout] -> Linear(n_classes).
    """

    def __init__(
        self,
        n_classes,
        channels=(16, 32, 64),
        hidden=64,
        size=64,
        in_channels=3,
        dropout=0.0,
        batch_norm=False,
    ):
        super().__init__()

        feature_layers = []
        current_in = in_channels
        current_size = size

        for out_ch in channels:
            feature_layers.append(nn.Conv2d(current_in, out_ch, kernel_size=3, padding=1))
            if batch_norm:
                feature_layers.append(nn.BatchNorm2d(out_ch))
            feature_layers.extend([
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
            current_in = out_ch
            current_size //= 2

        self.features = nn.Sequential(*feature_layers)

        flat_dim = current_in * current_size * current_size
        head_layers = [
            nn.Flatten(),
            nn.Linear(flat_dim, hidden),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            head_layers.append(nn.Dropout(dropout))
        head_layers.append(nn.Linear(hidden, n_classes))

        self.head = nn.Sequential(*head_layers)

    def forward(self, x):
        x = self.features(x)
        return self.head(x)
