from __future__ import annotations

import argparse
from pathlib import Path

import torch

from minimal_gpn.dataset import process_data
from minimal_gpn.model import MinimalGPN
from minimal_gpn.train import evaluate_model
from minimal_gpn.utils import resolve_device, save_json
from minimal_gpn.world import generate_world_seq


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on unseen worlds.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-worlds", type=int, default=500)
    parser.add_argument("--tail-start", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--save-plot", type=str, default=None)
    return parser


def _plot_curve(per_timestep_accuracy: list[float], output_path: str) -> None:
    import matplotlib.pyplot as plt

    x = list(range(1, len(per_timestep_accuracy) + 1))
    y = per_timestep_accuracy

    plt.figure(figsize=(8, 4))
    plt.plot(x, y, linewidth=2)
    plt.xlabel("Timestep")
    plt.ylabel("Accuracy")
    plt.title("Per-timestep next-token accuracy")
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    args = _build_arg_parser().parse_args()
    device = resolve_device(args.device)

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "config" not in checkpoint:
        raise KeyError("Checkpoint must include full config under key 'config'.")

    config = checkpoint["config"]
    model = MinimalGPN(**config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    seq_cfg = config["sequence"]
    world_seq = generate_world_seq(
        labels=seq_cfg["tokens_list"],
        coord_range=tuple(seq_cfg["coord_range"]),
        tokens_amount=tuple(seq_cfg["tokens_amount"]),
        sequence_length=int(seq_cfg["sequence_length"]),
        min_distance=float(seq_cfg["min_distance"]),
        batch_size=int(args.test_worlds),
        no_repeats=bool(seq_cfg["no_repeats"]),
    )

    tokens, directions, targets = process_data(world_seq)
    tail_start = args.tail_start if args.tail_start is not None else int(config["training"].get("tail_start", 35))

    metrics = evaluate_model(
        model=model,
        tokens=tokens,
        directions=directions,
        targets=targets,
        device=device,
        tail_start=tail_start,
    )

    print(f"overall_accuracy: {metrics['overall_accuracy']:.4f}")
    print(f"tail_mean_accuracy@{metrics['tail_start']}: {metrics['tail_mean_accuracy']:.4f}")

    output_json = args.output_json
    if output_json is None:
        output_json = str(checkpoint_path.parent / "eval_metrics.json")
    save_json(output_json, metrics)
    print(f"saved metrics: {output_json}")

    if args.save_plot:
        _plot_curve(metrics["per_timestep_accuracy"], args.save_plot)
        print(f"saved curve: {args.save_plot}")


if __name__ == "__main__":
    main()
