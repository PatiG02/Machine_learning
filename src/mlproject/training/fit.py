"""Training loop with callbacks (W7). Complete, do not change: it uses your train_one_epoch (W4)."""

import time

import torch

from mlproject.training.trainer import train_one_epoch


def validate(model, loader, loss_fn):
    """Mean loss and accuracy over all examples of loader, in one pass, without gradients."""
    model.eval()
    total, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            total += loss_fn(out, y).item() * len(x)
            correct += (out.argmax(dim=1) == y).sum().item()
            count += len(x)
    return total / count, correct / count


def fit(model, train, val, loss_fn, optimizer, epochs, callbacks=(), log=None):
    """At most `epochs` epochs. After each epoch computes train_loss, val_loss and val_accuracy, passes them to
    log(metrics, epoch), for example to MLflow, and to on_epoch_end of every callback. Stops when a callback
    returns True. Returns the number of epochs run."""
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        metrics = {"train_loss": train_one_epoch(model, train, loss_fn, optimizer)}
        metrics["val_loss"], metrics["val_accuracy"] = validate(model, val, loss_fn)
        metrics["epoch_seconds"] = time.perf_counter() - start
        if log is not None:
            log(metrics, epoch)
        print(f"epoch {epoch:>2}: train loss {metrics['train_loss']:.4f}, val loss {metrics['val_loss']:.4f}, "
              f"val accuracy {metrics['val_accuracy']:.4f} ({metrics['epoch_seconds']:.0f} s)", flush=True)
        # a list, not a generator: every callback sees every epoch, even when an earlier one says stop
        if any([callback.on_epoch_end(epoch, metrics, model) for callback in callbacks]):
            return epoch
    return epochs
