"""Minimal runnable package for sequential token-world modeling."""

from .config import get_profile_config, list_profiles
from .dataset import OnTheFlySeqDataset, process_data
from .model import MinimalGPN
from .train import train_model, evaluate_model
from .world import TokenInstance, TokenWorld, build_4x4_range_world, generate_world_seq

__all__ = [
    "TokenInstance",
    "TokenWorld",
    "build_4x4_range_world",
    "generate_world_seq",
    "process_data",
    "OnTheFlySeqDataset",
    "MinimalGPN",
    "train_model",
    "evaluate_model",
    "get_profile_config",
    "list_profiles",
]
