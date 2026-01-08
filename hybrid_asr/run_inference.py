
import os
import sys
# Add parent directory to path first!
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import whisper
from transformers import AutoTokenizer

from hybrid_asr.model import HybridASRModel

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Load Model
    print("Loading HybridASRModel...")
    model = HybridASRModel().to(device)
    
    # 2. Load Trained Connector weights
    checkpoint_path = "hybrid_asr/checkpoints/hybrid_asr_epoch_3.pt"
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        connector_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.connector.load_state_dict(connector_state)
    else:
        print(f"Warning: Checkpoint {checkpoint_path} not found! Running untrained.")

    model.eval()

    # 3. Load Tokenizer
    model_name = "Ribin/t5-base_detoxParaphraser"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 4. Load Audio
    # Using the same file user tested with before
    audio_path = os.path.join(os.path.dirname(__file__), "3.ogg") 
    
    if not os.path.exists(audio_path):
        # Fallback to a LibriSpeech file if 2.ogg doesn't exist/moved
        # Just grab the first file from our CSV
        import pandas as pd
        csv_path = "data/librispeech_dev_clean.csv"
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            audio_path = df.iloc[0]['audio_path']
            print(f"2.ogg not found, using LibriSpeech sample: {audio_path}")
            
    print(f"Loading Audio: {audio_path}")
    
    # Process Audio
    audio = whisper.load_audio(audio_path)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).unsqueeze(0).to(device)
    
    # 5. Generate
    print("\nGenerating text...")
    with torch.no_grad():
        generated_ids = model.generate(
            mel, 
            max_length=100, 
            num_beams=5, 
            repetition_penalty=2.0, 
            no_repeat_ngram_size=2,
            early_stopping=True
        ) # Beam search with penalties for better quality
        
    transcription = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    print("\n" + "="*40)
    print("PREDICTION (Epoch 3):")
    print("="*40)
    print(transcription)
    print("="*40)

if __name__ == "__main__":
    main()
