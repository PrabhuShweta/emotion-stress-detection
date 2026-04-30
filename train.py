import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from PIL import Image
import os
from torchvision import transforms
from models.hybrid_model import EmotionHybridModel

# --- 1. Custom Multimodal Dataset ---
class EmotionDataset(Dataset):
    def __init__(self, audio_path, label_path, img_dir, valid_txt):
        self.audio_data = np.load(audio_path).astype(np.float32)
        self.labels = np.load(label_path) - 1 # Adjust 1-8 to 0-7 for PyTorch
        self.img_dir = img_dir
        
        with open(valid_txt, 'r') as f:
            self.image_names = [line.strip() for line in f.readlines()]
            
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Load Image
        img_path = os.path.join(self.img_dir, self.image_names[idx])
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        
        # Load Audio and Label
        audio = torch.tensor(self.audio_data[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, audio, label

# --- 2. Training Setup ---
def train():
    # Paths
    PROCESSED_DIR = r"C:\SHWETA\emotion_stress_detection\data\processed"
    
    dataset = EmotionDataset(
        audio_path=os.path.join(PROCESSED_DIR, "X_audio.npy"),
        label_path=os.path.join(PROCESSED_DIR, "y_labels.npy"),
        img_dir=os.path.join(PROCESSED_DIR, "face_crops"),
        valid_txt=os.path.join(PROCESSED_DIR, "valid_images.txt")
    )

    # Split: 80% Train, 20% Val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

    # Initialize Model, Loss, and Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmotionHybridModel(num_classes=8).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    print(f"Starting Training on {device}...")

    # --- 3. Training Loop ---
    epochs = 20
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for images, audios, labels in train_loader:
            images, audios, labels = images.to(device), audios.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, audios)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, audios, labels in val_loader:
                images, audios, labels = images.to(device), audios.to(device), labels.to(device)
                outputs = model(images, audios)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(train_loader):.4f} - Val Acc: {100 * correct / total:.2f}%")

    # Save the trained model
    torch.save(model.state_dict(), "emotion_hybrid_model.pth")
    print("✅ Model saved as emotion_hybrid_model.pth")

if __name__ == "__main__":
    train()