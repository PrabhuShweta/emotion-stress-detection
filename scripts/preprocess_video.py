import cv2
import os
import numpy as np
from tqdm import tqdm

# Absolute Paths - Double check these match your C:\SHWETA folder
RAW_VIDEO_PATH = r"C:\SHWETA\emotion_stress_detection\data\raw\Video_Speech_Actors"
SAVE_PATH = r"C:\SHWETA\emotion_stress_detection\data\processed\face_crops"

def extract_faces_robust():
    # 1. Ensure the save directory is clean
    if not os.path.exists(SAVE_PATH):
        os.makedirs(SAVE_PATH, exist_ok=True)
    
    # Load the face detector
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    count = 0
    
    print(f"Searching for videos in: {RAW_VIDEO_PATH}")

    # 2. Find all video files
    all_videos = []
    for root, dirs, files in os.walk(RAW_VIDEO_PATH):
        for file in files:
            if file.lower().endswith(('.mp4', '.m4v', '.mov')):
                all_videos.append(os.path.join(root, file))

    print(f"Found {len(all_videos)} total video files.")

    if len(all_videos) == 0:
        print("❌ Still no videos found. Please check your folder structure!")
        return

    # 3. Process each video
    for video_path in tqdm(all_videos):
        file_name = os.path.basename(video_path)
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            continue
        
        # Get total frames and jump to the middle (where emotion is most visible)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
        
        # Read the frame
        ret, frame = cap.read()
        
        # Logic to handle face detection
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
            
            # Fallback: if no face in middle, try the 10th frame
            if len(faces) == 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
                ret, frame = cap.read()
                if ret:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

            # ONLY SAVE THE LARGEST FACE (Fixes the 2852 duplication issue)
            if len(faces) > 0:
                # Sort by area (width * height) and take the largest
                faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                (x, y, w, h) = faces[0]
                
                # Crop and resize to standard 224x224
                face = frame[y:y+h, x:x+w]
                face = cv2.resize(face, (224, 224))
                
                # Save as .jpg
                save_name = os.path.splitext(file_name)[0] + ".jpg"
                cv2.imwrite(os.path.join(SAVE_PATH, save_name), face)
                count += 1
        
        cap.release()

    print(f"\n✅ Success! Saved {count} unique face crops to {SAVE_PATH}")

if __name__ == "__main__":
    extract_faces_robust()