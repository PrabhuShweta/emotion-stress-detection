import os
import numpy as np
import librosa
import re
from tqdm import tqdm

# Paths
FACE_CROPS_DIR = r"C:\SHWETA\emotion_stress_detection\data\processed\face_crops"
RAW_AUDIO_DIR = r"C:\SHWETA\emotion_stress_detection\data\raw\Audio_Speech_Actors"
SAVE_PATH = r"C:\SHWETA\emotion_stress_detection\data\processed"

def get_comparison_key(filename):
    """
    Extracts the emotion, intensity, and actor parts of the code.
    Example: 01-01-05-01-01-01-01 -> matches on 05-01-01-01-01
    This ignores the 'Modality' (01 vs 03) which causes mismatches.
    """
    match = re.search(r"\d{2}-\d{2}-(\d{2}-\d{2}-\d{2}-\d{2}-\d{2})", filename)
    return match.group(1) if match else None

def align_and_sync():
    final_audio_features = []
    final_labels = []
    valid_images = []

    # 1. Map Image Codes
    image_map = {}
    for f in os.listdir(FACE_CROPS_DIR):
        key = get_comparison_key(f)
        if key:
            image_map[key] = f

    # 2. Map Audio Codes
    audio_map = {}
    for root, dirs, files in os.walk(RAW_AUDIO_DIR):
        for f in files:
            if f.endswith(".wav"):
                key = get_comparison_key(f)
                if key:
                    audio_map[key] = os.path.join(root, f)
    
    print(f"Unique Images Indexed: {len(image_map)}")
    print(f"Unique Audio Indexed: {len(audio_map)}")

    # 3. Find Matches
    common_keys = sorted(list(set(image_map.keys()) & set(audio_map.keys())))
    print(f"✅ Success! Found {len(common_keys)} perfectly matching pairs.")

    if len(common_keys) == 0:
        print("❌ Still no matches. This suggests your Audio and Video files are from different actors/emotions.")
        return

    for key in tqdm(common_keys):
        # Audio Processing
        audio_path = audio_map[key]
        y_audio, sr = librosa.load(audio_path, res_type='kaiser_fast')
        mfccs = np.mean(librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=40).T, axis=0)
        
        # Label is the first part of our key (the emotion code)
        label = int(key.split('-')[0])
        
        final_audio_features.append(mfccs)
        final_labels.append(label)
        valid_images.append(image_map[key])

    # 4. Final Save
    np.save(os.path.join(SAVE_PATH, "X_audio.npy"), np.array(final_audio_features))
    np.save(os.path.join(SAVE_PATH, "y_labels.npy"), np.array(final_labels))
    
    with open(os.path.join(SAVE_PATH, "valid_images.txt"), "w") as f:
        for img in valid_images:
            f.write(f"{img}\n")

    print(f"\n🚀 Ready for Training! Final Dataset: {len(final_audio_features)} samples.")

if __name__ == "__main__":
    align_and_sync()