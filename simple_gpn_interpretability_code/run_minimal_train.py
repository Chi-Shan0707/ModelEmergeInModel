from __future__ import annotations

import argparse
from pathlib import Path

from minimal_gpn.config import get_profile_config, list_profiles
from minimal_gpn.model import MinimalGPN
from minimal_gpn.train import train_model
from minimal_gpn.utils import make_run_dir, resolve_device, save_json, set_seed


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train minimal sequential world model.")
    parser.add_argument("--profile", type=str, default="medium-gpu8g")
    parser.add_argument("--list-profiles", action="store_true")

    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--batch-per-epoch", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)

    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--embedding-size", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)

    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--resume-checkpoint", type=str, default=None)
    return parser


def _apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    mapping = {
        ("training", "epochs"): args.epochs,
        ("training", "batch_size"): args.batch_size,
        ("training", "batch_per_epoch"): args.batch_per_epoch,
        ("training", "learning_rate"): args.learning_rate,
        ("training", "num_workers"): args.num_workers,
        ("training", "save_every"): args.save_every,
        ("model", "hidden_size"): args.hidden_size,
        ("model", "embedding_size"): args.embedding_size,
        ("model", "n_layers"): args.n_layers,
        ("model", "dropout"): args.dropout,
        ("sequence", "sequence_length"): args.sequence_length,
        ("training", "seed"): args.seed,
    }

    for (section, key), value in mapping.items():
        if value is not None:
            config[section][key] = value

    return config


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.list_profiles:
        for name, desc in list_profiles().items():
            print(f"{name}: {desc}")
        return

    config = get_profile_config(args.profile)
    config = _apply_overrides(config, args)

    seed = int(config["training"]["seed"])
    set_seed(seed)

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    model = MinimalGPN(**config["model"])

    run_name = args.run_name or f"{config['meta']['profile']}_seed{seed}"
    run_dir = make_run_dir(output_dir=args.output_dir, run_name=run_name)
    save_json(run_dir / "run_config.json", config)

    history = train_model(
        model=model,
        seq_config=config["sequence"],
        train_config=config["training"],
        device=device,
        run_dir=Path(run_dir),
        full_config=config,
        resume_checkpoint=args.resume_checkpoint,
    )

    if history:
        last = history[-1]
        print(
            f"Training done. last_epoch={int(last['epoch'])}, "
            f"loss={last['loss']:.4f}, acc={last['accuracy']:.4f}"
        )
    print(f"Artifacts saved in: {run_dir}")


if __name__ == "__main__":
    main()
