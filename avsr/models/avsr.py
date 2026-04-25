from __future__ import annotations

import torch
import torch.nn as nn


class AudioEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
        )
        self.rnn = nn.LSTM(128, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.frontend(x)
        x = x.transpose(1, 2)
        x, _ = self.rnn(x)
        return x


class VisualEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.cnn3d = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((None, 6, 6)),
        )
        self.proj = nn.Linear(64 * 6 * 6, hidden_dim * 2)
        self.rnn = nn.LSTM(hidden_dim * 2, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x [B,T,1,H,W] -> [B,1,T,H,W]
        x = x.transpose(1, 2)
        x = self.cnn3d(x)
        x = x.transpose(1, 2).flatten(-3)
        x = self.proj(x)
        x, _ = self.rnn(x)
        return x


class BaselineAVSR(nn.Module):
    """
    Baseline methodology:
    audio CNN+BiLSTM + video 3D-CNN+BiLSTM + late fusion BiLSTM + CTC.
    """

    def __init__(self, vocab_size: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.audio_encoder = AudioEncoder(hidden_dim=hidden_dim)
        self.visual_encoder = VisualEncoder(hidden_dim=hidden_dim)
        self.fusion = nn.LSTM(hidden_dim * 4, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        a = self.audio_encoder(audio)
        v = self.visual_encoder(video)
        t = min(a.size(1), v.size(1))
        z = torch.cat([a[:, :t], v[:, :t]], dim=-1)
        z, _ = self.fusion(z)
        return self.head(z)


class SotaAVSR(nn.Module):
    """
    Stronger methodology:
    dual-encoder + cross-modal transformer fusion + CTC decoding.
    """

    def __init__(self, vocab_size: int, hidden_dim: int = 384, num_layers: int = 6, nhead: int = 8) -> None:
        super().__init__()
        self.audio_encoder = AudioEncoder(hidden_dim=hidden_dim // 2)
        self.visual_encoder = VisualEncoder(hidden_dim=hidden_dim // 2)
        self.audio_proj = nn.Linear(hidden_dim, hidden_dim)
        self.video_proj = nn.Linear(hidden_dim, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=nhead, dim_feedforward=hidden_dim * 4, dropout=0.1, batch_first=True
        )
        self.cross_modal = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        a = self.audio_proj(self.audio_encoder(audio))
        v = self.video_proj(self.visual_encoder(video))
        t = min(a.size(1), v.size(1))
        fused = 0.5 * (a[:, :t] + v[:, :t])
        fused = self.cross_modal(fused)
        fused = self.norm(fused)
        return self.head(fused)

