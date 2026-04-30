import cv2
import torch
import numpy as np
import librosa
import sounddevice as sd
from scipy.io.wavfile import write
from torchvision import transforms
from PIL import Image
from models.hybrid_model import EmotionHybridModel

# --- Configuration ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "emotion_hybrid_model.pth"
DURATION = 3  # seconds of audio to record
FS = 22050    # Sample rate

# Emotion mapping (RAVDESS standard)
EMOTIONS = {0:'Neutral', 1:'Calm', 2:'Happy', 3:'Sad', 4:'Angry', 5:'Fearful', 6:'Disgust', 7:'Surprised'}

# --- Load Model ---
model = EmotionHybridModel(num_classes=8).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# --- Preprocessing ---
img_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_stress_level(emotion_idx, confidence):
    # Logic: Negative emotions (Sad, Angry, Fearful, Disgust) contribute to stress score
    stress_emotions = [3, 4, 5, 6]
    if emotion_idx in stress_emotions:
        return confidence * 100
    return (1 - confidence) * 30 # Low base stress for positive emotions

# --- Main Loop ---
def start_demo():
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    print("🎤 Recording 3 seconds of audio... Speak now!")
    # Record Audio
    audio_recording = sd.rec(int(DURATION * FS), samplerate=FS, channels=1)
    sd.wait()
    
    # Process Audio Features (MFCC)
    audio_flat = audio_recording.flatten()
    mfccs = np.mean(librosa.feature.mfcc(y=audio_flat, sr=FS, n_mfcc=40).T, axis=0)
    audio_tensor = torch.tensor(mfccs).float().unsqueeze(0).to(DEVICE)

    print("📸 Capturing Face...")
    ret, frame = cap.read()
    if ret:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        
        if len(faces) > 0:
            # Take largest face
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            x, y, w, h = faces[0]
            face_img = frame[y:y+h, x:x+w]
            
            # Convert to PIL and Transform
            pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
            img_tensor = img_transforms(pil_img).unsqueeze(0).to(DEVICE)

            # --- PREDICT ---
            with torch.no_grad():
                output = model(img_tensor, audio_tensor)
                probabilities = torch.nn.functional.softmax(output, dim=1)
                conf, pred = torch.max(probabilities, 1)
                
                emotion_idx = pred.item()
                confidence = conf.item()
                
            # UI Overlay
            emotion_name = EMOTIONS[emotion_idx]
            stress = get_stress_level(emotion_idx, confidence)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Emotion: {emotion_name} ({confidence*100:.1f}%)", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"STRESS SCORE: {stress:.1f}%", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        cv2.imshow('Emotion & Stress Detection Demo', frame)
        cv2.waitKey(0) # Press any key to close

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    start_demo()