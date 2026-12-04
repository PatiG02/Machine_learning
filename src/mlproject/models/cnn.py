"""A simple convolutional network (W6, task Z3). Fill in __init__ and forward."""

from torch import nn


class SimpleCNN(nn.Module):
    """Blocks Conv2d(3x3, padding 1) -> ReLU -> MaxPool2d(2), one per entry of channels,
    then the classifier: Flatten -> Linear(hidden) -> ReLU -> Linear(n_classes).

    Every block keeps the height and width (padding 1) and the pooling halves them, so after three blocks
    a 64x64 image becomes 8x8 maps: the first Linear gets channels[-1] * 8 * 8 numbers.
    """

    def __init__(self, n_classes, channels=(16, 32, 64), hidden=64, size=64, in_channels=3):
        super().__init__()

        feature_layers = []
        current_in = in_channels
        current_size = size

        for out_ch in channels:
            feature_layers.extend([
                nn.Conv2d(current_in, out_ch, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
            current_in = out_ch
            current_size //= 2

        self.features = nn.Sequential(*feature_layers)

        flat_dim = current_in * current_size * current_size
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.head(x)
