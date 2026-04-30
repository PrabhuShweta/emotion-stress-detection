import os
import librosa
import numpy as np
from tqdm import tqdm

RAW_AUDIO_PATH = r"C:\SHWETA\emotion_stress_detection\data\raw\Audio_Speech_Actors"
SAVE_PATH = r"C:\SHWETA\emotion_stress_detection\data\processed"

def sync_audio_extraction():
    X, y = [], []
    
    # 1. Find all audio files regardless of folder depth
    all_audio = []
    for root, dirs, files in os.walk(RAW_AUDIO_PATH):
        for file in files:
            if file.lower().endswith('.wav'):
                all_audio.append(os.path.join(root, file))
    
    # 2. Sort them to match the face_crops sorting
    all_audio.sort()
    
    print(f"Syncing {len(all_audio)} audio files...")

    for file_path in tqdm(all_audio):
        file_name = os.path.basename(file_path)
        
        # RAVDESS naming: 03-01-05-... (3rd part is emotion)
        parts = file_name.split('-')
        if len(parts) < 3: continue
        
        emotion = int(parts[2])
        
        # Extract features
        y_audio, sr = librosa.load(file_path, res_type='kaiser_fast')
        mfccs = np.mean(librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=40).T, axis=0)
        
        X.append(mfccs)
        y.append(emotion)

    # Save
    np.save(os.path.join(SAVE_PATH, "X_audio.npy"), np.array(X))
    np.save(os.path.join(SAVE_PATH, "y_labels.npy"), np.array(y))
    print(f"✅ Sync Complete! {len(X)} audio samples matched to faces.")

if __name__ == "__main__":
    sync_audio_extraction()