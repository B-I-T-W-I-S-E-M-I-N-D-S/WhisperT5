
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
    EPOCHS = 10 # INCREASED from 3 to 10
    BATCH_SIZE = 4 
    LEARNING_RATE = 1e-4
    GRADIENT_ACCUMULATION_STEPS = 4
    OUTPUT_DIR = "hybrid_asr/checkpoints"
    LOAD_CHECKPOINT = "hybrid_asr/checkpoints/hybrid_asr_epoch_3.pt" # Resume from epoch 3
    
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

    # --- Tokenizer ---
    t5_model_name = "Ribin/t5-base_detoxParaphraser"
    tokenizer = AutoTokenizer.from_pretrained(t5_model_name)
    
    # --- Dataset & Loader ---
    dataset = SpeechDataset(df, tokenizer)
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # --- Model ---
    model = HybridASRModel(t5_model_name=t5_model_name)
    model.to(device)
    
    # Load previous checkpoint if exists
    if os.path.exists(LOAD_CHECKPOINT):
        print(f"Resuming from checkpoint: {LOAD_CHECKPOINT}")
        state = torch.load(LOAD_CHECKPOINT, map_location=device)
        model.connector.load_state_dict(state)
    else:
        print("No checkpoint found to resume from, starting fresh.")

    model.train() 
    
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=LEARNING_RATE)
    
    total_steps = len(train_loader) * EPOCHS // GRADIENT_ACCUMULATION_STEPS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=100, num_training_steps=total_steps)

    optimizer.zero_grad()
    
    print(f"Starting extended training for {EPOCHS} more epochs...")
    
    for epoch in range(EPOCHS):
        display_epoch = epoch + 4 # Since we resumed from epoch 3 (conceptually)
        print(f"\nExtended Epoch {display_epoch}/{EPOCHS + 3}")
        progress_bar = tqdm(train_loader, desc="Training")
        
        total_loss = 0
        
        for step, batch in enumerate(progress_bar):
            mel = batch["mel"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(mel=mel, labels=labels)
            loss = outputs.loss / GRADIENT_ACCUMULATION_STEPS
            loss.backward()
            
            total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
            
            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
            progress_bar.set_postfix({"loss": total_loss / (step + 1)})
            
        # Ensure directory exists
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
            
        save_path = os.path.join(OUTPUT_DIR, f"hybrid_asr_epoch_{display_epoch}.pt")
        torch.save(model.connector.state_dict(), save_path)
        print(f"Saved connector checkpoint to {save_path}")

    print("Extended Training Complete!")

if __name__ == "__main__":
    train()
