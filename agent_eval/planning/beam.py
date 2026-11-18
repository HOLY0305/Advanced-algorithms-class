from __future__ import annotations

from typing import Protocol, Sequence, TypeVar


class ScoredNode(Protocol):
    score: float | None
    creation_index: int


T = TypeVar("T", bound=ScoredNode)


def rank_nodes(nodes: Sequence[T]) -> list[T]:
    return sorted(nodes, key=lambda node: (-(node.score if node.score is not None else -1.0), node.creation_index))


def retain_beam(nodes: Sequence[T], width: int) -> tuple[list[T], list[T]]:
    if width <= 0:
        raise ValueError("beam width must be positive")
    ranked = rank_nodes(nodes)
    return ranked[:width], ranked[width:]
