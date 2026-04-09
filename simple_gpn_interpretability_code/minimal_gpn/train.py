from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import OnTheFlySeqDataset
from .utils import save_json, seed_worker


def _build_loader(seq_config: dict, train_config: dict) -> DataLoader:
    batch_size = int(train_config["batch_size"])
    batch_per_epoch = int(train_config["batch_per_epoch"])
    samples_per_epoch = batch_size * batch_per_epoch

    dataset = OnTheFlySeqDataset(
        seq_config=seq_config,
        samples_per_epoch=samples_per_epoch,
        seed=int(train_config["seed"]),
    )

    generator = torch.Generator()
    generator.manual_seed(int(train_config["seed"]))

    num_workers = int(train_config.get("num_workers", 0))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return loader


def _save_checkpoint(
    checkpoint_path: Path,
    *,
    epoch: int,
    model: nn.Module,
    optimizer: Adam,
    loss: float,
    config: dict[str, Any],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "loss": loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        checkpoint_path,
    )


def _load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: Adam,
    device: torch.device,
) -> tuple[int, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = int(checkpoint["epoch"]) + 1
    return start_epoch, checkpoint


def train_model(
    model: nn.Module,
    seq_config: dict,
    train_config: dict,
    device: torch.device,
    run_dir: Path,
    full_config: dict,
    resume_checkpoint: str | None = None,
) -> list[dict[str, float]]:
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=float(train_config["learning_rate"]))
    loader = _build_loader(seq_config=seq_config, train_config=train_config)

    run_dir.mkdir(parents=True, exist_ok=True)
    save_every = int(train_config.get("save_every", 10))
    epochs = int(train_config["epochs"])

    if resume_checkpoint:
        start_epoch, _ = _load_checkpoint(
            checkpoint_path=Path(resume_checkpoint),
            model=model,
            optimizer=optimizer,
            device=device,
        )
    else:
        start_epoch = 0

    history: list[dict[str, float]] = []

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_count = 0

        progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}", unit="batch")
        for tokens, directions, targets in progress:
            tokens = tokens.to(device)
            directions = directions.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens, directions)

            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            optimizer.step()

            preds = torch.argmax(logits, dim=-1)
            correct = int((preds == targets).sum().item())
            count = int(targets.numel())

            total_loss += float(loss.item())
            total_correct += correct
            total_count += count

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{(correct / max(count, 1)):.4f}",
            )

        avg_loss = total_loss / max(len(loader), 1)
        avg_acc = total_correct / max(total_count, 1)
        epoch_metrics = {
            "epoch": float(epoch),
            "loss": float(avg_loss),
            "accuracy": float(avg_acc),
        }
        history.append(epoch_metrics)

        print(f"[epoch {epoch}] loss={avg_loss:.4f} accuracy={avg_acc:.4f}")

        if (epoch % save_every == 0) or (epoch == epochs - 1):
            _save_checkpoint(
                checkpoint_path=run_dir / f"epoch_{epoch}.pth",
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                loss=avg_loss,
                config=full_config,
            )

    save_json(run_dir / "train_history.json", {"history": history})
    return history


def evaluate_model(
    model: nn.Module,
    *,
    tokens: torch.Tensor,
    directions: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    tail_start: int = 35,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        logits = model(tokens.to(device), directions.to(device))
        preds = torch.argmax(logits, dim=-1).cpu()

    correct = (preds == targets.cpu())
    per_timestep_acc = correct.float().mean(dim=0)
    overall_acc = float(correct.float().mean().item())

    tail_start = min(max(tail_start, 0), per_timestep_acc.numel())
    tail_mean_acc = float(per_timestep_acc[tail_start:].mean().item()) if tail_start < per_timestep_acc.numel() else overall_acc

    return {
        "overall_accuracy": overall_acc,
        "tail_start": int(tail_start),
        "tail_mean_accuracy": tail_mean_acc,
        "per_timestep_accuracy": [float(x) for x in per_timestep_acc.tolist()],
    }
