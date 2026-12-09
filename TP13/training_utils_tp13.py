"""Provided training loops and plots for EE-411 TP13."""

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torchvision


def train_epoch(model, train_dataloader, optimizer, device):
    """Train for one epoch and return the mean loss per example."""
    model.to(device)
    model.train()
    total_loss, num_examples = 0.0, 0
    for data, target in train_dataloader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(data), target)
        loss.backward()
        optimizer.step()
        # The last batch can be smaller, so count examples rather than batches.
        total_loss += loss.item() * target.shape[0]
        num_examples += target.shape[0]
    if num_examples == 0:
        raise ValueError("The training dataloader is empty.")
    return total_loss / num_examples


def fit(model, train_dataloader, optimizer, epochs, device):
    """Train for several epochs and return the list of training losses."""
    losses = []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_dataloader, optimizer, device)
        losses.append(loss)
        print(f"Epoch {epoch}/{epochs}: loss = {loss:.4f}")
    return losses


def evaluate(model, dataloader, device):
    """Return mean cross-entropy and accuracy in percent."""
    model.to(device)
    model.eval()
    total_loss, correct, num_examples = 0.0, 0, 0
    with torch.no_grad():
        for data, target in dataloader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += F.cross_entropy(output, target, reduction="sum").item()
            correct += (output.argmax(dim=1) == target).sum().item()
            num_examples += target.shape[0]
    if num_examples == 0:
        raise ValueError("The evaluation dataloader is empty.")
    return total_loss / num_examples, 100.0 * correct / num_examples


def predict(model, test_dataloader, device, verbose=True, label="Evaluation set"):
    """Compatibility with earlier TPs; evaluate returns the same two values."""
    loss, accuracy = evaluate(model, test_dataloader, device)
    if verbose:
        print(f"{label}: loss = {loss:.4f}, accuracy = {accuracy:.1f}%")
    return loss, accuracy


def visualize_images(dataloader, mean=None, std=None):
    """Display up to ten images, undoing normalization separately per channel."""
    images = next(iter(dataloader))[0][:10].detach().cpu().clone()
    if std is not None:
        scale = torch.as_tensor(std, dtype=images.dtype).cpu().view(1, -1, 1, 1)
        images = images * scale
    if mean is not None:
        shift = torch.as_tensor(mean, dtype=images.dtype).cpu().view(1, -1, 1, 1)
        images = images + shift
    grid = torchvision.utils.make_grid(images, nrow=5, padding=10)
    _, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(grid.clamp(0, 1).permute(1, 2, 0).numpy(), interpolation="nearest")
    ax.axis("off")
    return ax


def plot_histories(histories, title):
    """Compare training losses from a dictionary of named runs."""
    _, ax = plt.subplots()
    for name, losses in histories.items():
        ax.plot(range(1, len(losses) + 1), losses, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean training cross-entropy")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_loss(losses, ylim=None):
    """Plot one training run on its own figure."""
    ax = plot_histories({"Training": losses}, "Training loss")
    if ylim is not None:
        ax.set_ylim(ylim)
    return ax
