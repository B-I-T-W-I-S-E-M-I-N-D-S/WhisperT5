
# Hybrid ASR: Whisper Encoder + T5 Decoder

This project implements a **Hybrid Automatic Speech Recognition (ASR)** model by splicing together:
1.  **Encoder**: `openai/whisper-base` (Frozen, 512 dim)
2.  **Decoder**: `Ribin/t5-base_detoxParaphraser` (Frozen, 768 dim)
3.  **Connector**: A Trainable **MLP** (Linear -> GELU -> Linear) mapping 512 -> 768.

## Structure
- `hybrid_asr/model.py`: The `HybridASRModel` class definition.
- `hybrid_asr/train.py`: Training loop (from scratch).
- `hybrid_asr/train_extended.py`: Resume training from checkpoints.
- `hybrid_asr/run_inference.py`: Run inference on audio files.
- `hybrid_asr/prepare_data.py`: Download LibriSpeech `dev-clean`.

## Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Install `ffmpeg` (required for Whisper).

## Quick Start

### 1. Prepare Data
Download a standard dataset (LibriSpeech):
```bash
python hybrid_asr/prepare_data.py
```
This will verify/download data to `data/`.

### 2. Train
Train the connector (Whisper and T5 are frozen):
```bash
python hybrid_asr/train.py
```
Checkpoints are saved to `hybrid_asr/checkpoints/`.

### 3. Inference
Run the model on an audio file:
```bash
python hybrid_asr/run_inference.py
```

## Architecture
- **Whisper Base**: Processes audio into 3000 frames (30s) of size 512.
- **MLP Connector**: Maps 512 -> 2048 -> 768.
- **T5 Base**: Autoregressively generates text from the connector output.
