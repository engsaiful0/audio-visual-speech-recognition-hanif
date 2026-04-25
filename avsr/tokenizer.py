from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CharTokenizer:
    alphabet: str = " abcdefghijklmnopqrstuvwxyz'"

    def __post_init__(self) -> None:
        # CTC blank id is 0.
        self.blank_id = 0
        self.char_to_id = {ch: idx + 1 for idx, ch in enumerate(self.alphabet)}
        self.id_to_char = {idx: ch for ch, idx in self.char_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.alphabet) + 1

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text.lower().strip():
            if ch in self.char_to_id:
                ids.append(self.char_to_id[ch])
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.id_to_char[i] for i in ids if i in self.id_to_char).strip()

    def ctc_greedy_decode(self, logits_ids: list[int]) -> str:
        collapsed: list[int] = []
        prev = self.blank_id
        for idx in logits_ids:
            if idx != prev and idx != self.blank_id:
                collapsed.append(idx)
            prev = idx
        return self.decode(collapsed)

