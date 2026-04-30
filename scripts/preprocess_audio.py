import os
import librosa
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

# Configuration
RAW_PATH = os.getenv("RAW_DATA_PATH") + "/Audio_Speech_Actors"
SAVE_PATH = os.getenv("PROCESSED_DATA_PATH")

def extract_features():
    X, y = [], []
    
    # Check if directory exists
    if not os.path.exists(RAW_PATH):
        print(f"Error: Path {RAW_PATH} not found!")
        return

    print(f"Starting Audio Extraction from: {RAW_PATH}")
    
    # Loop through Actors
    for actor_folder in tqdm(os.listdir(RAW_PATH)):
        actor_path = os.path.join(RAW_PATH, actor_folder)
        
        if os.path.isdir(actor_path):
            for file in os.listdir(actor_path):
                # Filename example: 03-01-06-01-01-01-01.wav
                # Part 3 (index 2) is the emotion
                parts = file.split('-')
                emotion = int(parts[2])
                
                # Load audio
                file_path = os.path.join(actor_path, file)
                audio, sr = librosa.load(file_path, res_type='kaiser_fast')
                
                # Extract MFCCs and take the mean (Simplification for now)
                mfccs = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
                
                X.append(mfccs)
                y.append(emotion)

    # Save to processed folder
    os.makedirs(SAVE_PATH, exist_ok=True)
    np.save(f"{SAVE_PATH}/X_audio.npy", np.array(X))
    np.save(f"{SAVE_PATH}/y_labels.npy", np.array(y))
    print(f"✅ Success! Saved {len(X)} processed audio samples to {SAVE_PATH}")

if __name__ == "__main__":
    extract_features()