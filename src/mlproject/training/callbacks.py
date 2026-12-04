"""Callbacks for fit() (W7, task Z1): keep the best model and stop when validation stops improving.

fit() calls on_epoch_end(epoch, metrics, model) of every callback after each epoch; metrics is a dict such as
{"train_loss": 0.23, "val_loss": 0.36, "val_accuracy": 0.877}. A callback returns True to stop training.
"""

import copy


def is_better(value, best, mode="min", min_delta=0.0):
    """True when value improves on best by more than min_delta. best=None means nothing seen yet."""
    if best is None:
        return True
    return value < best - min_delta if mode == "min" else value > best + min_delta


class BestModel:
    """Keeps a copy of the weights from the epoch with the best value of `monitor` ("min" or "max");
    restore() puts them back into the model. Like ModelCheckpoint(save_top_k=1) in Lightning, but in memory."""

    def __init__(self, monitor="val_loss", mode="min"):
        self.monitor, self.mode = monitor, mode
        self.best = None        # best value of the monitored metric so far
        self.best_epoch = None
        self.state = None       # copy of model.state_dict() from best_epoch

    def on_epoch_end(self, epoch, metrics, model):
        """If metrics[self.monitor] is better than self.best, remember the value, the epoch and a copy of the
        weights (copy.deepcopy(model.state_dict())). Never stops training: returns False."""
        val = metrics[self.monitor]
        if is_better(val, self.best, mode=self.mode):
            self.best = val
            self.best_epoch = epoch
            self.state = copy.deepcopy(model.state_dict())
        return False

    def restore(self, model):
        """Loads the remembered weights into model."""
        if self.state is not None:
            model.load_state_dict(self.state)


class EarlyStopping:
    """Stops training when `monitor` has not improved by more than min_delta for `patience` epochs in a row."""

    def __init__(self, monitor="val_loss", mode="min", patience=3, min_delta=0.0):
        self.monitor, self.mode, self.patience, self.min_delta = monitor, mode, patience, min_delta
        self.best = None
        self.bad_epochs = 0         # epochs in a row without improvement
        self.stopped_epoch = None   # the epoch after which training stopped, None if it did not

    def on_epoch_end(self, epoch, metrics, model):
        """Updates best and bad_epochs; when bad_epochs reaches patience, sets stopped_epoch and returns True."""
        val = metrics[self.monitor]
        if is_better(val, self.best, mode=self.mode, min_delta=self.min_delta):
            self.best = val
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1

        if self.bad_epochs >= self.patience:
            self.stopped_epoch = epoch
            return True
        return False
