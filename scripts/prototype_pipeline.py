import cv2
import librosa
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Paths (Adjust to your specific Actor 01 files)
VIDEO_PATH = r"C:\SHWETA\emotion_stress_detection\data\raw\Video_Speech_Actors\Video_Speech_Actor_01\01-01-01-01-01-01-01.mp4"
AUDIO_PATH = r"C:\SHWETA\emotion_stress_detection\data\raw\Audio_Speech_Actors\Actor_01\03-01-01-01-01-01-01.wav"

def test_audio():
    print("--- Testing Audio Branch ---")
    y, sr = librosa.load(AUDIO_PATH)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    print(f"Audio Shape (MFCCs): {mfccs.shape}")
    return mfccs

def test_vision():
    print("\n--- Testing Vision Branch ---")
    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, frame = cap.read()
    if ret:
        print(f"Video Frame Detected. Resolution: {frame.shape[1]}x{frame.shape[0]}")
        # Show a test frame
        cv2.imshow("Test Frame", frame)
        cv2.waitKey(2000) # Show for 2 seconds
        cv2.destroyAllWindows()
    cap.release()

if __name__ == "__main__":
    try:
        test_audio()
        test_vision()
        print("\n✅ Sanity check passed! The data is readable.")
    except Exception as e:
        print(f"❌ Sanity check failed: {e}")