from __future__ import annotations

from copy import deepcopy
import string


_BASE_CONFIG = {
    "model": {
        "tokens_size": 26,
        "directions_size": 2,
        "embedding_size": 192,
        "hidden_size": 384,
        "n_layers": 3,
        "dropout": 0.0,
        "output_size": 26,
        "layer_norm": False,
    },
    "sequence": {
        "tokens_list": list(string.ascii_lowercase),
        "coord_range": (-4.0, 4.0),
        "tokens_amount": (4, 6),
        "sequence_length": 100,
        "min_distance": 0.25,
        "no_repeats": False,
    },
    "training": {
        "epochs": 20,
        "batch_size": 256,
        "batch_per_epoch": 200,
        "learning_rate": 2e-4,
        "num_workers": 2,
        "seed": 42,
        "save_every": 5,
        "tail_start": 35,
    },
    "meta": {
        "profile": "medium-gpu8g",
        "description": "Balanced default for an 8GB GPU.",
    },
}


_PROFILE_OVERRIDES = {
    "quick-smoke": {
        "model": {
            "embedding_size": 128,
            "hidden_size": 128,
            "n_layers": 2,
        },
        "sequence": {
            "sequence_length": 60,
        },
        "training": {
            "epochs": 2,
            "batch_size": 64,
            "batch_per_epoch": 20,
            "num_workers": 0,
            "save_every": 1,
            "tail_start": 20,
        },
        "meta": {
            "description": "Fast smoke profile for quick sanity checks.",
        },
    },
    "medium-gpu8g": {
        "meta": {
            "description": "Balanced default for an 8GB GPU.",
        },
    },
    "paper-like-ref": {
        "model": {
            "embedding_size": 200,
            "hidden_size": 512,
            "n_layers": 3,
            "dropout": 0.0,
        },
        "sequence": {
            "sequence_length": 100,
        },
        "training": {
            "epochs": 80,
            "batch_size": 512,
            "batch_per_epoch": 200,
            "learning_rate": 2e-4,
            "num_workers": 2,
            "save_every": 10,
            "tail_start": 35,
        },
        "meta": {
            "description": "Closer to repository defaults and paper scale.",
        },
    },
}


def _deep_update(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def get_profile_config(profile_name: str) -> dict:
    if profile_name not in _PROFILE_OVERRIDES:
        supported = ", ".join(sorted(_PROFILE_OVERRIDES))
        raise ValueError(f"Unknown profile '{profile_name}'. Supported: {supported}")

    config = deepcopy(_BASE_CONFIG)
    config = _deep_update(config, deepcopy(_PROFILE_OVERRIDES[profile_name]))
    config["meta"]["profile"] = profile_name
    return config


def list_profiles() -> dict[str, str]:
    profiles = {}
    for name, block in _PROFILE_OVERRIDES.items():
        desc = block.get("meta", {}).get("description", "")
        profiles[name] = desc
    return profiles
