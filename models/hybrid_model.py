import torch
import torch.nn as nn
import torchvision.models as models

class EmotionHybridModel(nn.Module):
    def __init__(self, num_classes=8):
        super(EmotionHybridModel, self).__init__()
        
        # 1. Vision Branch: Using a pre-trained MobileNetV2 (Lightweight and fast)
        self.vision_branch = models.mobilenet_v2(pretrained=True)
        # Modify the last layer to output 128 features instead of 1000
        self.vision_branch.classifier[1] = nn.Linear(self.vision_branch.last_channel, 128)
        
        # 2. Audio Branch: Simple MLP for MFCC features (Input size = 40)
        self.audio_branch = nn.Sequential(
            nn.Linear(40, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        
        # 3. Fusion Layer: Combines 128 (Vision) + 128 (Audio) = 256
        self.fusion = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes) # Final 8 emotions
        )

    def forward(self, image, audio):
        # Process both branches
        v_feat = self.vision_branch(image)
        a_feat = self.audio_branch(audio)
        
        # Concatenate (Join them together)
        combined = torch.cat((v_feat, a_feat), dim=1)
        
        # Final classification
        output = self.fusion(combined)
        return output