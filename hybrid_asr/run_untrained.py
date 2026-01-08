
import os
import sys
# Add parent directory to path so we can import whisper (if running from source)
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import whisper
from transformers import AutoTokenizer # Use AutoTokenizer for T5
from hybrid_asr.model import HybridASRModel

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. Load Model
    print("Loading HybridASRModel...")
    model = HybridASRModel().to(device)
    model.eval()

    # 2. Load Tokenizer
    model_name = "Ribin/t5-base_detoxParaphraser"
    print(f"Loading Tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 3. Load and Process Audio using Whisper
    audio_path = os.path.join(os.path.dirname(__file__), "2.ogg")
    print(f"Loading Audio: {audio_path}")
    
    # Load audio
    audio = whisper.load_audio(audio_path)
    # Pad/Trim to 30s (Whisper requirement)
    audio = whisper.pad_or_trim(audio)
    # Log-Mel Spectrogram
    mel = whisper.log_mel_spectrogram(audio).unsqueeze(0).to(device) # Add batch dim
    
    # 4. Run Generation
    print("\nGenerating text (untrained connector)...")
    with torch.no_grad():
        # Generate tokens
        generated_ids = model.generate(mel, max_length=50)
        
    # 5. Decode
    transcription = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    print("\n" + "="*40)
    print("UNTRAINED PREDICTION:")
    print("="*40)
    print(transcription)
    print("="*40)
    print("\n(Note: This should be gibberish or random words because the connector is random!)")

if __name__ == "__main__":
    main()
