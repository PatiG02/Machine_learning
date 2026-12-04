"""ResNet18 with ImageNet weights and a new head (W7, tasks Z2 and Z3)."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

WEIGHTS = ResNet18_Weights.DEFAULT   # IMAGENET1K_V1; WEIGHTS.transforms() is the matching preprocessing


class PretrainedResNet(nn.Module):
    """ResNet18 from torchvision; its last layer fc (512 -> 1000 ImageNet classes) replaced by 512 -> n_classes.

    freeze(): only fc is trained; the rest keeps requires_grad=False and stays in eval mode even after
    model.train(), so BatchNorm keeps its ImageNet statistics. unfreeze(): everything is trained.
    """

    def __init__(self, n_classes, freeze=True, weights=WEIGHTS):
        super().__init__()
        self.net = resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_classes)
        self.frozen = False
        if freeze:
            self.freeze()

    def freeze(self):
        """requires_grad=False for every parameter except those of self.net.fc; self.frozen = True."""
        for param in self.net.parameters():
            param.requires_grad = False
        for param in self.net.fc.parameters():
            param.requires_grad = True
        self.frozen = True

    def unfreeze(self):
        """requires_grad=True for every parameter; self.frozen = False."""
        for param in self.net.parameters():
            param.requires_grad = True
        self.frozen = False

    def train(self, mode=True):
        """nn.Module.train, and then, if mode is True and the network is frozen: self.net in eval mode, only
        self.net.fc in training mode. model.eval() calls train(False). Returns self."""
        super().train(mode)
        if mode and self.frozen:
            self.net.eval()
            self.net.fc.train()
        return self

    def forward(self, x):
        return self.net(x)
