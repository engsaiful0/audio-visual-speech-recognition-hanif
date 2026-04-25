# Audio-Visual Speech Recognition (AVSR) on GRID

This repository provides a **paper-oriented AVSR framework** in Python with:
- A **baseline methodology** (CNN/RNN late-fusion + CTC).
- A **stronger cutting-edge methodology** (dual encoder + transformer fusion + CTC).
- End-to-end **training and validation Word Error Rate (WER)** reporting.

## 1) Methodologies

### Baseline (for fair comparison)
- Audio encoder: 1D CNN + BiLSTM
- Visual encoder: 3D CNN + BiLSTM
- Late fusion: BiLSTM
- Objective: CTC
- Decoder: greedy CTC

### Stronger / Paper candidate
- Dual modality encoders (audio + video)
- Transformer cross-modal fusion (multi-head self-attention stack)
- Objective: CTC
- Decoder: greedy CTC

This gives a reproducible baseline and a stronger model to target lower WER.

## 2) Install

```bash
pip install -r requirements.txt
```

## 3) Train and Validate

### Baseline run
```bash
python scripts/train_avsr.py --methodology baseline --config avsr/configs/baseline.yaml
```

### SOTA run
```bash
python scripts/train_avsr.py --methodology sota --config avsr/configs/sota.yaml
```

Every epoch prints:
- `train_loss`, `train_wer`
- `val_loss`, `val_wer`

Best validation checkpoint is saved in `checkpoints/`.

## 4) Recommended paper reporting format

After running both methods, report:

| Method | Train WER (%) | Validation WER (%) | Notes |
|---|---:|---:|---|
| Baseline CNN/RNN + CTC | XX.XX | XX.XX | Reproducible baseline |
| Transformer Fusion AVSR (proposed) | XX.XX | XX.XX | Lower WER target |

## 5) Practical tips for lowest WER

- Use mixed precision (`torch.cuda.amp`) on GPU.
- Add SpecAugment for audio and time-mask/crop jitter for video.
- Use beam search with an external language model for decoding.
- Train longer and tune learning-rate schedule (warmup + cosine decay).
- Use speaker-balanced split and multiple seeds.

## 6) Dataset assumptions

Expected layout:
- `dataset/s1/audio/*.wav`
- `dataset/s1/video/*.mpg`
- `dataset/s1/alignment/*.align`
- ... for multiple speakers (`s1 ... sN`)

The text transcription is parsed from `.align` files by skipping silence tokens (`sil`, `sp`).

