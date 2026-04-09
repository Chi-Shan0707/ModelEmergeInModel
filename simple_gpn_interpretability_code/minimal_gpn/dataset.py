from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .world import generate_world_seq


@dataclass
class SequenceConfig:
    tokens_list: list[str]
    coord_range: tuple[float, float]
    tokens_amount: tuple[int, int]
    sequence_length: int
    min_distance: float = 0.25
    no_repeats: bool = False


def process_data(
    world_seq_map: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    all_tokens: list[torch.Tensor] = []
    all_directions: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for _, sequences in world_seq_map.items():
        token_sequence, direction_sequence = sequences

        tokens_np = np.array([token.one_hot_vector for token in token_sequence[:-1]], dtype=np.float32)
        directions_np = np.array(direction_sequence, dtype=np.float32)
        targets_np = np.array(
            [token.labels_list.index(token.label) for token in token_sequence[1:]],
            dtype=np.int64,
        )

        all_tokens.append(torch.tensor(tokens_np, dtype=torch.float32))
        all_directions.append(torch.tensor(directions_np, dtype=torch.float32))
        all_targets.append(torch.tensor(targets_np, dtype=torch.long))

    return torch.stack(all_tokens), torch.stack(all_directions), torch.stack(all_targets)


class OnTheFlySeqDataset(Dataset):
    """
    Generates one synthetic world sequence per sample and keeps dataset memory usage minimal.
    """

    def __init__(
        self,
        seq_config: dict,
        samples_per_epoch: int,
        seed: int = 42,
    ) -> None:
        self.seq_config = SequenceConfig(**seq_config)
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(np.random.randint(0, 2**32 - 1))
        world_seq = generate_world_seq(
            labels=self.seq_config.tokens_list,
            coord_range=self.seq_config.coord_range,
            tokens_amount=self.seq_config.tokens_amount,
            sequence_length=self.seq_config.sequence_length,
            min_distance=self.seq_config.min_distance,
            batch_size=1,
            no_repeats=self.seq_config.no_repeats,
            rng=rng,
        )

        tokens, directions, targets = process_data(world_seq)

        # Returning [T, D] per sample keeps DataLoader output at [B, T, D].
        return tokens[0], directions[0], targets[0]
