from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


StateKey = tuple[int, ...]


@dataclass(slots=True)
class TransitionMemory:
    decay: float
    min_count: float
    max_edges: int
    edges: dict[StateKey, dict[StateKey, float]] = field(init=False)
    edge_count: int = field(init=False, default=0)
    global_next: dict[StateKey, float] = field(init=False)

    def __post_init__(self) -> None:
        self.edges: dict[StateKey, dict[StateKey, float]] = defaultdict(dict)
        self.edge_count = 0
        self.global_next = defaultdict(float)

    def _decay_counts(self, trans: dict[StateKey, float]) -> None:
        to_del = []
        for key, count in trans.items():
            new_count = count * (1.0 - self.decay)
            if new_count < self.min_count:
                to_del.append(key)
            else:
                trans[key] = new_count
        for key in to_del:
            del trans[key]
            self.edge_count -= 1

    def add(self, prev: StateKey, nxt: StateKey, weight: float = 1.0) -> None:
        trans = self.edges[prev]
        if nxt not in trans:
            self.edge_count += 1
        trans[nxt] = trans.get(nxt, 0.0) + weight
        self.global_next[nxt] = self.global_next.get(nxt, 0.0) + weight
        self._decay_counts(trans)
        self._prune_if_needed()

    def predict(self, prev: StateKey) -> tuple[StateKey | None, float]:
        trans = self.edges.get(prev)
        if not trans:
            approx_prev = self._approximate_source(prev)
            trans = self.edges.get(approx_prev) if approx_prev is not None else None
        if not trans:
            if not self.global_next:
                return None, 0.0
            nxt, count = max(self.global_next.items(), key=lambda kv: kv[1])
            total = sum(self.global_next.values())
            confidence = 0.0 if total <= 0 else 0.5 * (count / total)
            return nxt, float(confidence)
        nxt, count = max(trans.items(), key=lambda kv: kv[1])
        total = sum(trans.values())
        confidence = 0.0 if total <= 0 else count / total
        return nxt, float(confidence)

    def _approximate_source(self, prev: StateKey) -> StateKey | None:
        prev_set = set(prev)
        if not prev_set:
            return None
        best_key: StateKey | None = None
        best_score = 0.0
        for key in self.edges.keys():
            key_set = set(key)
            inter = len(prev_set & key_set)
            if inter == 0:
                continue
            union = max(1, len(prev_set | key_set))
            score = inter / union
            if score > best_score:
                best_score = score
                best_key = key
        return best_key if best_score >= 0.2 else None

    def _prune_if_needed(self) -> None:
        if self.edge_count <= self.max_edges:
            return
        # Global prune of weakest transitions.
        flat: list[tuple[StateKey, StateKey, float]] = []
        for src, dsts in self.edges.items():
            for dst, w in dsts.items():
                flat.append((src, dst, w))
        flat.sort(key=lambda x: x[2])
        remove_n = max(1, len(flat) // 10)
        for src, dst, _ in flat[:remove_n]:
            if dst in self.edges[src]:
                del self.edges[src][dst]
                self.edge_count -= 1
