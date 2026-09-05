import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import get_trueface_model
import os

# --- Configurations ---
DATA_DIR = 'dataset'
MODEL_SAVE_PATH = 'trueface_model.pth'
BATCH_SIZE = 16
EPOCHS = 20 # Increased slightly for deep memorization

# --- Preprocessing ---
train_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- Load Dataset (100% Training, NO Split) ---
train_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transforms)
print(f"Classes found: {train_dataset.class_to_idx}") 
print(f"Total images for forced memorization: {len(train_dataset)}")

# Load all data into the trainer
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# --- Initialize Model ---
device = torch.device("cpu")
model = get_trueface_model(num_classes=3, freeze_features=True).to(device)

optimizer = optim.AdamW([
    {'params': model.layer4.parameters(), 'lr': 0.0001}, 
    {'params': model.fc.parameters(), 'lr': 0.001}       
], weight_decay=0.01)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1) 

# --- Training Loop ---
print("Starting 100% Data Training on CPU for truefaceAI...")

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # Calculate training accuracy as we go
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    train_acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(train_loader):.4f} | Memorization Accuracy: {train_acc:.2f}%")

# Force save the final epoch model
torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"\nTraining Complete! Model forcefully saved to {MODEL_SAVE_PATH}.")
print("The model has now seen and learned from 100% of the dataset.")