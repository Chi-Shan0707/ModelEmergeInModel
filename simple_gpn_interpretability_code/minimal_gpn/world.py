from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class TokenInstance:
    label: str
    coordinates: tuple[float, float]
    labels_list: list[str]

    @property
    def one_hot_vector(self) -> np.ndarray:
        one_hot = np.zeros(len(self.labels_list), dtype=np.float32)
        index = self.labels_list.index(self.label)
        one_hot[index] = 1.0
        return one_hot


class TokenWorld:
    def __init__(
        self,
        labels: Iterable[str],
        coord_range: tuple[float, float],
        num_tokens_range: tuple[int, int],
        min_distance: float = 0.25,
        no_repeats: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.labels = list(labels)
        self.coord_range = coord_range
        self.min_distance = min_distance
        self.rng = rng or np.random.default_rng()
        self.tokens: list[TokenInstance] = []
        self._populate_world(num_tokens_range, no_repeats=no_repeats)

    def _populate_world(self, num_tokens_range: tuple[int, int], no_repeats: bool = False) -> None:
        token_count = int(self.rng.integers(num_tokens_range[0], num_tokens_range[1] + 1))
        available_labels = set(self.labels)

        center_label = str(self.rng.choice(list(available_labels)))
        self.tokens.append(TokenInstance(center_label, (0.0, 0.0), self.labels))

        if no_repeats:
            available_labels.remove(center_label)

        for _ in range(token_count - 1):
            label_pool = list(available_labels) if no_repeats else self.labels
            label = str(self.rng.choice(label_pool))
            coord = self._sample_non_overlapping_coord()
            self.tokens.append(TokenInstance(label, coord, self.labels))
            if no_repeats and label in available_labels:
                available_labels.remove(label)

    def _sample_non_overlapping_coord(self, max_tries: int = 1000) -> tuple[float, float]:
        lower, upper = self.coord_range
        for _ in range(max_tries):
            x = float(self.rng.uniform(lower, upper))
            y = float(self.rng.uniform(lower, upper))
            candidate = np.array([x, y], dtype=np.float32)

            valid = True
            for token in self.tokens:
                placed = np.array(token.coordinates, dtype=np.float32)
                if np.linalg.norm(candidate - placed) < self.min_distance:
                    valid = False
                    break
            if valid:
                return (x, y)

        raise RuntimeError("Could not sample non-overlapping token coordinates.")

    def get_random_token(self, rng: np.random.Generator | None = None) -> TokenInstance:
        generator = rng or self.rng
        return generator.choice(self.tokens)


def build_4x4_range_world(
    labels: list[str],
    tokens_amount: tuple[int, int] = (4, 6),
    min_distance: float = 0.25,
    no_repeats: bool = False,
    rng: np.random.Generator | None = None,
) -> TokenWorld:
    """
    Construct the paper-style world in continuous coordinates within [-4, 4].
    """
    return TokenWorld(
        labels=labels,
        coord_range=(-4.0, 4.0),
        num_tokens_range=tokens_amount,
        min_distance=min_distance,
        no_repeats=no_repeats,
        rng=rng,
    )


def generate_gaze_sequence(
    world: TokenWorld,
    sequence_length: int,
    start_token: TokenInstance | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[list[TokenInstance], list[tuple[float, float]]]:
    generator = rng or world.rng
    token_sequence: list[TokenInstance] = []
    displacement_sequence: list[tuple[float, float]] = []

    if start_token is None:
        center_tokens = [t for t in world.tokens if t.coordinates == (0.0, 0.0)]
        current_token = center_tokens[0] if center_tokens else generator.choice(world.tokens)
    else:
        current_token = start_token

    token_sequence.append(current_token)

    for _ in range(sequence_length):
        next_token = generator.choice(world.tokens)
        while next_token is current_token:
            next_token = generator.choice(world.tokens)

        dx = float(next_token.coordinates[0] - current_token.coordinates[0])
        dy = float(next_token.coordinates[1] - current_token.coordinates[1])
        displacement_sequence.append((dx, dy))
        token_sequence.append(next_token)
        current_token = next_token

    return token_sequence, displacement_sequence


def generate_world_seq(
    labels: list[str],
    coord_range: tuple[float, float],
    tokens_amount: tuple[int, int],
    sequence_length: int,
    *,
    min_distance: float = 0.25,
    batch_size: int = 1,
    no_repeats: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[TokenWorld, tuple[list[TokenInstance], list[tuple[float, float]]]]:
    generator = rng or np.random.default_rng()
    world_sequence_map: dict[TokenWorld, tuple[list[TokenInstance], list[tuple[float, float]]]] = {}

    for _ in range(batch_size):
        world = TokenWorld(
            labels=labels,
            coord_range=coord_range,
            num_tokens_range=tokens_amount,
            min_distance=min_distance,
            no_repeats=no_repeats,
            rng=generator,
        )
        token_seq, direction_seq = generate_gaze_sequence(
            world=world,
            sequence_length=sequence_length,
            rng=generator,
        )
        world_sequence_map[world] = (token_seq, direction_seq)

    return world_sequence_map
