import torch.nn as nn
from torchvision import models

def get_trueface_model(num_classes=3, freeze_features=True):
    # Load ResNet18 with standard ImageNet weights
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    if freeze_features:
        # 1. Freeze ALL layers first
        for param in model.parameters():
            param.requires_grad = False
            
        # 2. UNFREEZE only layer4 (The "Goldilocks" zone)
        # This allows the model to learn specific fake/AI artifacts
        for param in model.layer4.parameters():
            param.requires_grad = True

    # 3. Replace the final layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_ftrs, num_classes)
    )
    
    return model