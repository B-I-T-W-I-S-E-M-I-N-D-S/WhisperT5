
import os
import sys
# Add parent directory to path so we can import hybrid_asr
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

from hybrid_asr.model import HybridASRModel
from hybrid_asr.dataset import SpeechDataset

def train():
    # --- Config ---
    EPOCHS = 3
    BATCH_SIZE = 4 # Small batch size for GPU memory safety
    LEARNING_RATE = 1e-4
    GRADIENT_ACCUMULATION_STEPS = 4
    OUTPUT_DIR = "hybrid_asr/checkpoints"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # --- Load Data ---
    csv_path = "data/librispeech_dev_clean.csv"
    if not os.path.exists(csv_path):
        print("Dataset CSV not found! Run prepare_data.py first.")
        return
        
    df = pd.read_csv(csv_path)
    # df = df.head(100) # Uncomment for quick debug
    
    print(f"Loaded {len(df)} samples.")

    # --- Tokenizer ---
    t5_model_name = "Ribin/t5-base_detoxParaphraser"
    tokenizer = AutoTokenizer.from_pretrained(t5_model_name)
    
    # --- Dataset & Loader ---
    dataset = SpeechDataset(df, tokenizer)
    
    # Custom collate fn might be needed if SpeechDataset didn't do padding perfectly,
    # but SpeechDataset does pad to max_length=128.
    # Whisper mels are always (80, 3000).
    # So default collate should work fine.
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0) # num_workers=0 for Windows safety

    # --- Model ---
    model = HybridASRModel(t5_model_name=t5_model_name)
    model.to(device)
    model.train() # Set to train mode (but components are frozen, so only connector trains)
    
    # Verify strict freezing (Just be safe)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {len(trainable_params)} tensors") # Should be 2 (weight + bias of connector)

    # --- Optimizer ---
    optimizer = AdamW(trainable_params, lr=LEARNING_RATE)
    
    # --- Scheduler ---
    total_steps = len(train_loader) * EPOCHS // GRADIENT_ACCUMULATION_STEPS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=total_steps)

    # --- Training Loop ---
    optimizer.zero_grad()
    
    for epoch in range(EPOCHS):
        print(f"\nExample Epoch {epoch+1}/{EPOCHS}")
        progress_bar = tqdm(train_loader, desc="Training")
        
        total_loss = 0
        
        for step, batch in enumerate(progress_bar):
            # Move to device
            mel = batch["mel"].to(device)       # (B, 80, 3000)
            labels = batch["labels"].to(device) # (B, 128)
            
            # Forward
            outputs = model(mel=mel, labels=labels)
            
            loss = outputs.loss
            
            # Normalize loss for gradient accumulation
            loss = loss / GRADIENT_ACCUMULATION_STEPS
            loss.backward()
            
            total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
            
            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
            progress_bar.set_postfix({"loss": total_loss / (step + 1)})
            
        # Save Checkpoint
        save_path = os.path.join(OUTPUT_DIR, f"hybrid_asr_epoch_{epoch+1}.pt")
        
        # Ensure directory exists (in case user deleted it mid-run)
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
            
        # Save only the connector! Saving the whole model is huge (1GB+) and redundant.
        connector_state = model.connector.state_dict()
        torch.save(connector_state, save_path)
        print(f"Saved connector checkpoint to {save_path}")

    print("Training Complete!")

if __name__ == "__main__":
    train()
