
import os
import pandas as pd
import torchaudio

def prepare_librispeech(root_dir="data"):
    print(f"Downloading LibriSpeech to {root_dir}...")
    
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)

    # Download LibriSpeech dev-clean
    # This automatically handles downloading and extracting
    dataset = torchaudio.datasets.LIBRISPEECH(root=root_dir, url="dev-clean", download=True)
    
    data = []
    print("Processing dataset...")
    
    # Iterate through the dataset using the internal walker to avoid loading audio
    # The _walker gives us the file ID stuff, we can construct path or just use what we know
    # torchaudio.datasets.LIBRISPEECH._walker yields file indices.
    
    # Actually, let's look at how LIBRISPEECH does it.
    # It constructs metadata.
    
    file_ids = dataset._walker
    for i, file_id in enumerate(file_ids):
        # file_id is typically "speaker-chapter-utterance"
        # We can use the dataset's internal method to get the path if possible, 
        # or just rely on the fact that we can call dataset.get_metadata(n) if available? 
        # No, let's just use the dataset item but wrap it in try-catch or simpler:
        # Just manually parse the file structure since we downloaded it.
        
        # Structure: data/LibriSpeech/dev-clean/speaker_id/chapter_id/speaker_id-chapter_id-utterance_id.flac
        parts = file_id.split("-")
        speaker_id, chapter_id, utterance_id = parts[0], parts[1], parts[2]
        
        flac_path = os.path.join(root_dir, "LibriSpeech", "dev-clean", speaker_id, chapter_id, f"{file_id}.flac")
        txt_path = os.path.join(root_dir, "LibriSpeech", "dev-clean", speaker_id, chapter_id, f"{file_id}.txt")
        
        # Wait, the txt file in LibriSpeech is per-chapter, not per-file.
        # "speaker_id-chapter_id.trans.txt"
        trans_path = os.path.join(root_dir, "LibriSpeech", "dev-clean", speaker_id, chapter_id, f"{speaker_id}-{chapter_id}.trans.txt")
        
        # We need to parse the trans file to get the text for this specific utterance
        # Implementation Detail:
        # To avoid reading the trans file 100 times, let's cache it.
        # BUT, standard torchaudio dataset does this parsing for us.
        # The error happened at `dataset[i]`.
        
        # Let's try to fix the BACKEND instead, or... 
        # simpler: just fix the script to manual parse.
        
        if not os.path.exists(trans_path):
            continue
            
        # Quick read of trans file
        # Format: "SPEAKER-CHAPTER-UTTERANCE TRANSCRIPT TEXT..."
        with open(trans_path, "r") as f:
            for line in f:
                # 1272-128104-0000 NOR IS MR QUILTER'S MANNER LESS INTERESTING...
                if line.startswith(file_id):
                    transcript = line.split(" ", 1)[1].strip().lower()
                    data.append({
                        "audio_path": os.path.abspath(flac_path),
                        "text": transcript
                    })
                    break
        
    # Save to CSV
    df = pd.DataFrame(data)
    csv_path = os.path.join(root_dir, "librispeech_dev_clean.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"Saved {len(df)} samples to {csv_path}")
    print("Sample:")
    print(df.head())
    
    return csv_path

if __name__ == "__main__":
    prepare_librispeech()
