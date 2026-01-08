
import torch
from torch.utils.data import Dataset
import whisper
import pandas as pd
import os

class SpeechDataset(Dataset):
    def __init__(self, data, tokenizer, sample_rate=16000):
        """
        Args:
            data: List of dicts or pandas DataFrame with keys 'audio_path' and 'text'
            tokenizer: T5 Tokenizer
        """
        self.data = data
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 1. Get Path and Text
        if isinstance(self.data, pd.DataFrame):
            row = self.data.iloc[idx]
            audio_path = row['audio_path']
            text = row['text']
        else:
            item = self.data[idx]
            audio_path = item['audio_path']
            text = item['text']

        # 2. Load Audio & Compute Log-Mel (Whisper)
        try:
            # Load audio (caches/resamples if needed)
            audio = whisper.load_audio(audio_path, sr=self.sample_rate)
            
            # Pad or trim to 30s (Whisper's fixed input size)
            audio = whisper.pad_or_trim(audio)
            
            # Compute Spectrogram
            mel = whisper.log_mel_spectrogram(audio)
        except Exception as e:
            print(f"Error loading audio {audio_path}: {e}")
            # Return dummy tensor in case of error to prevent crash (handle in collate if needed)
            mel = torch.zeros(80, 3000)

        # 3. Tokenize Text (T5)
        # T5 expects "labels" for training. 
        # We explicitly pad/truncate here, or let DataCollator handle it.
        # Here we do basic encoding.
        encoded_text = self.tokenizer(
            text, 
            padding="max_length", 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        )
        
        input_ids = encoded_text.input_ids.squeeze(0)
        attention_mask = encoded_text.attention_mask.squeeze(0)
        
        # Replace padding token id's of the labels by -100 so it's ignored by the loss
        input_ids[input_ids == self.tokenizer.pad_token_id] = -100

        return {
            "mel": mel,               # (80, 3000)
            "labels": input_ids,      # (seq_len,)
            "attention_mask": attention_mask # (seq_len,)
        }
