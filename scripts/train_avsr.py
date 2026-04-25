from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow running as `python scripts/train_avsr.py` from project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from avsr.data import GridCorpusDataset, avsr_collate_fn
from avsr.metrics import word_error_rate
from avsr.models import BaselineAVSR, SotaAVSR
from avsr.tokenizer import CharTokenizer


def build_model(name: str, vocab_size: int, cfg: dict) -> nn.Module:
    if name == "baseline":
        return BaselineAVSR(vocab_size=vocab_size, hidden_dim=cfg["model"]["hidden_dim"])
    if name == "sota":
        return SotaAVSR(
            vocab_size=vocab_size,
            hidden_dim=cfg["model"]["hidden_dim"],
            num_layers=cfg["model"]["num_layers"],
            nhead=cfg["model"]["nhead"],
        )
    raise ValueError(f"Unknown methodology: {name}")


def ctc_input_lengths(audio_lens: torch.Tensor, video_lens: torch.Tensor) -> torch.Tensor:
    # Audio encoder downsamples by 4 in time. Visual keeps T.
    audio_t = torch.clamp(audio_lens // 4, min=1)
    return torch.minimum(audio_t, video_lens)


def decode_batch(logits: torch.Tensor, tokenizer: CharTokenizer) -> list[str]:
    pred_ids = logits.argmax(dim=-1).cpu().tolist()
    return [tokenizer.ctc_greedy_decode(seq) for seq in pred_ids]


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    ctc_loss: nn.CTCLoss,
    tokenizer: CharTokenizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train() if optimizer is not None else model.eval()
    total_loss = 0.0
    refs: list[str] = []
    hyps: list[str] = []

    for batch in tqdm(loader, leave=False):
        audio = batch["audio"].to(device)
        video = batch["video"].to(device)
        targets = batch["targets"].to(device)
        target_lens = batch["target_lens"].to(device)
        input_lens = ctc_input_lengths(batch["audio_lens"], batch["video_lens"]).to(device)

        with torch.set_grad_enabled(optimizer is not None):
            logits = model(audio, video)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = ctc_loss(log_probs, targets, input_lens, target_lens)

            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        total_loss += loss.item()
        refs.extend(batch["texts"])
        hyps.extend(decode_batch(logits.detach(), tokenizer))

    avg_loss = total_loss / max(1, len(loader))
    wer = word_error_rate(refs, hyps)
    return avg_loss, wer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Audio-Visual Speech Recognition on GRID corpus.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--methodology", type=str, choices=["baseline", "sota"], required=True)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CharTokenizer()

    train_ds = GridCorpusDataset(
        root_dir=cfg["data"]["root_dir"],
        tokenizer=tokenizer,
        split="train",
        train_speakers=cfg["data"]["train_speakers"],
        audio_sample_rate=cfg["data"]["sample_rate"],
        video_size=cfg["data"]["video_size"],
    )
    val_ds = GridCorpusDataset(
        root_dir=cfg["data"]["root_dir"],
        tokenizer=tokenizer,
        split="val",
        train_speakers=cfg["data"]["train_speakers"],
        audio_sample_rate=cfg["data"]["sample_rate"],
        video_size=cfg["data"]["video_size"],
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        collate_fn=avsr_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        collate_fn=avsr_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(args.methodology, tokenizer.vocab_size, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=1e-4)
    ctc_loss = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)

    best_val_wer = float("inf")
    ckpt_dir = Path(cfg["train"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    epochs = cfg["train"]["epochs"]
    print(f"Methodology: {args.methodology}")
    for epoch in range(1, epochs + 1):
        train_loss, train_wer = run_epoch(model, train_loader, optimizer, ctc_loss, tokenizer, device)
        val_loss, val_wer = run_epoch(model, val_loader, None, ctc_loss, tokenizer, device)
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_wer={train_wer:.4f} | "
            f"val_loss={val_loss:.4f} val_wer={val_wer:.4f}"
        )
        if val_wer < best_val_wer:
            best_val_wer = val_wer
            ckpt_path = ckpt_dir / f"{args.methodology}_best.pt"
            torch.save({"model": model.state_dict(), "config": cfg, "best_val_wer": best_val_wer}, ckpt_path)
            print(f"Saved best checkpoint -> {ckpt_path}")

    print(f"Best validation WER ({args.methodology}): {best_val_wer:.4f}")


if __name__ == "__main__":
    main()

