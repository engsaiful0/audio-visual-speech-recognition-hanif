from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset
from torchvision.io import read_video

from avsr.tokenizer import CharTokenizer


def parse_align_to_text(align_path: Path) -> str:
    words: list[str] = []
    with align_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            token = parts[2].lower()
            if token in {"sil", "sp"}:
                continue
            words.append(token)
    return " ".join(words)


@dataclass
class AVSRSample:
    audio_path: Path
    video_path: Path
    text: str


class GridCorpusDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        root_dir: str,
        tokenizer: CharTokenizer,
        split: str = "train",
        train_speakers: int = 8,
        audio_sample_rate: int = 16000,
        video_size: int = 96,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.tokenizer = tokenizer
        self.audio_sample_rate = audio_sample_rate
        self.video_size = video_size

        speaker_dirs = sorted([p for p in self.root_dir.iterdir() if p.is_dir() and p.name.startswith("s")])
        split_idx = min(train_speakers, len(speaker_dirs))
        if split == "train":
            selected = speaker_dirs[:split_idx]
        else:
            selected = speaker_dirs[split_idx:]
        if not selected:
            raise ValueError(f"No speakers selected for split={split}.")

        self.samples: list[AVSRSample] = []
        for spk in selected:
            align_dir = spk / "alignment"
            audio_dir = spk / "audio"
            video_dir = spk / "video"
            for align_path in sorted(align_dir.glob("*.align")):
                stem = align_path.stem
                audio_path = audio_dir / f"{stem}.wav"
                video_path = video_dir / f"{stem}.mpg"
                if not audio_path.exists() or not video_path.exists():
                    continue
                text = parse_align_to_text(align_path)
                if text:
                    self.samples.append(AVSRSample(audio_path, video_path, text))

        if not self.samples:
            raise ValueError(f"No valid AV samples found in {root_dir}.")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_audio(self, path: Path) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        wav = wav.mean(dim=0, keepdim=True)
        if sr != self.audio_sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.audio_sample_rate)
        return wav.squeeze(0)

    def _load_video(self, path: Path) -> torch.Tensor:
        # video: [T, H, W, C] uint8
        video, _, _ = read_video(str(path), pts_unit="sec")
        video = video.float() / 255.0
        if video.ndim != 4 or video.shape[0] == 0:
            raise ValueError(f"Empty/corrupt video: {path}")
        video = video.mean(dim=-1, keepdim=False)  # grayscale [T,H,W]
        video = video.unsqueeze(1)  # [T,1,H,W]
        video = F.interpolate(video, size=(self.video_size, self.video_size), mode="bilinear", align_corners=False)
        return video

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.samples[index]
        audio = self._load_audio(item.audio_path)
        video = self._load_video(item.video_path)
        text_ids = torch.tensor(self.tokenizer.encode(item.text), dtype=torch.long)
        return {
            "audio": audio,
            "video": video,
            "text": item.text,
            "target_ids": text_ids,
        }


def avsr_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    bsz = len(batch)
    audio_lens = torch.tensor([x["audio"].shape[0] for x in batch], dtype=torch.long)
    video_lens = torch.tensor([x["video"].shape[0] for x in batch], dtype=torch.long)
    tgt_lens = torch.tensor([x["target_ids"].shape[0] for x in batch], dtype=torch.long)

    max_audio = int(audio_lens.max().item())
    max_video_t = int(video_lens.max().item())
    max_tgt = int(tgt_lens.max().item())
    c, h, w = batch[0]["video"].shape[1:]

    audio = torch.zeros((bsz, max_audio), dtype=torch.float32)
    video = torch.zeros((bsz, max_video_t, c, h, w), dtype=torch.float32)
    targets = torch.zeros((bsz, max_tgt), dtype=torch.long)

    texts: list[str] = []
    for i, sample in enumerate(batch):
        a = sample["audio"]
        v = sample["video"]
        t = sample["target_ids"]
        audio[i, : a.shape[0]] = a
        video[i, : v.shape[0]] = v
        targets[i, : t.shape[0]] = t
        texts.append(sample["text"])

    return {
        "audio": audio,
        "audio_lens": audio_lens,
        "video": video,
        "video_lens": video_lens,
        "targets": targets,
        "target_lens": tgt_lens,
        "texts": texts,
    }

