
import torch
import sys
import os

# Add parent directory to path so we can import hybrid_asr
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from hybrid_asr.model import HybridASRModel

def test_model_structure():
    print("Initializing HybridASRModel...")
    # Use 'cpu' for quick structural testing if no GPU, but we have GPU so let's verify on cuda if possible
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = HybridASRModel().to(device)
    
    print("\n[Verification 1] Checking Trainable Parameters:")
    trainable_params = []
    frozen_params = []
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_params.append(name)
        else:
            frozen_params.append(name)
            
    print(f"Total Params: {len(trainable_params) + len(frozen_params)}")
    print(f"Trainable Params: {len(trainable_params)}")
    
    # Expected: Only connector params should be trainable
    all_connector = all("connector" in name for name in trainable_params)
    if all_connector and len(trainable_params) > 0:
        print("✅ SUCCESS: Only connector parameters are trainable.")
    else:
        print("❌ FAILURE: Unexpected trainable parameters found!")
        for name in trainable_params:
            print(f"  - {name}")

    print("\n[Verification 2] Checking Component Dimensions:")
    print(f"Whisper Encoder Output Dim: {model.whisper_dim}")
    print(f"T5 Decoder Input Dim: {model.t5_dim}")
    print(f"Connector: {model.connector.in_features} -> {model.connector.out_features}")
    
    if model.connector.in_features == 512 and model.connector.out_features == 768:
        print("✅ SUCCESS: Connector dimensions match (512 -> 768).")
    else:
        print("❌ FAILURE: Connector dimensions incorrect.")

    print("\n[Verification 3] Forward Pass Test:")
    # Dummy Inputs
    batch_size = 2
    time_steps = 3000 # Whisper expects exactly 3000 frames (30 seconds)
    n_mels = 80
    seq_len = 10
    
    # Random Mel Spectrogram: (batch, n_mels, time)
    dummy_mel = torch.randn(batch_size, n_mels, time_steps).to(device)
    # Random Input IDs (Target Text): (batch, seq_len)
    dummy_input_ids = torch.randint(0, 32000, (batch_size, seq_len)).to(device)
    
    try:
        logits = model(dummy_mel, dummy_input_ids)
        print(f"Logits Shape: {logits.shape}")
        
        # Expected: (batch, seq_len, vocab_size)
        # T5 vocab size is typically 32128
        expected_shape = (batch_size, seq_len, model.t5.config.vocab_size)
        
        if logits.shape == expected_shape:
            print("✅ SUCCESS: Forward pass output shape is correct.")
        else:
            print(f"❌ FAILURE: Output shape mismatch. Expected {expected_shape}, got {logits.shape}")
            
    except Exception as e:
        print(f"❌ FAILURE: Forward pass raised an exception: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model_structure()
