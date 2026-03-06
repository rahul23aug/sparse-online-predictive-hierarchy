from __future__ import annotations

from collections import deque
from typing import Deque, Generic, Iterable, Iterator, TypeVar

T = TypeVar("T")


class RingBuffer(Generic[T]):
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self._buf: Deque[T] = deque(maxlen=capacity)

    def append(self, item: T) -> None:
        self._buf.append(item)

    def values(self) -> list[T]:
        return list(self._buf)

    def __len__(self) -> int:
        return len(self._buf)

    def __iter__(self) -> Iterator[T]:
        return iter(self._buf)

    def extend(self, items: Iterable[T]) -> None:
        self._buf.extend(items)
