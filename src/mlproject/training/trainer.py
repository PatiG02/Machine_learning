"""Reusable training loop (W4, task Z1/Z3). From W5 on, every model is trained with it.

Check it with:
    uv run pytest exercises/w04
"""

import torch


def train_one_epoch(model, loader, loss_fn, optimizer):
    """One pass over loader with a step per batch. Returns the mean loss over all examples of the epoch.

    Per batch: zero the gradients, compute the loss, backward, optimizer step. Put the model in training
    mode first (model.train()). The mean is over examples, so weight each batch loss by the batch size:
    the last batch may be smaller.
    """
    model.train()
    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        predictions = model(X_batch)
        loss = loss_fn(predictions, y_batch)
        loss.backward()
        optimizer.step()

        batch_size = X_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples if total_samples > 0 else 0.0


def evaluate(model, loader, loss_fn):
    """Mean loss over all examples of loader, without changing the model and without gradients.

    Use model.eval() and torch.no_grad(). Weight each batch loss by the batch size.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            predictions = model(X_batch)
            loss = loss_fn(predictions, y_batch)

            batch_size = X_batch.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples if total_samples > 0 else 0.0
