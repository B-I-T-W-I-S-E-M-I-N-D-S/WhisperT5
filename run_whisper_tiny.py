
import whisper
import os
import torch

def main():
    print(f"PyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        print("CUDA is available. Using GPU.")
        device = "cuda"
    else:
        print("CUDA is NOT available. Using CPU.")
        device = "cpu"

    model_name = "tiny"
    audio_path = os.path.join(os.path.dirname(__file__), "4.ogg")
    
    print(f"Loading {model_name} model on {device}...")
    try:
        model = whisper.load_model(model_name, device=device)
        print(f"Model loaded successfully on {model.device}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    print(f"Transcribing {audio_path}...")
    if not os.path.exists(audio_path):
        print(f"Error: Audio file not found at {audio_path}")
        return

    result = model.transcribe(audio_path)
    print("\nTranscription Result:")
    print("-" * 20)
    print(result["text"])
    print("-" * 20)

if __name__ == "__main__":
    main()
