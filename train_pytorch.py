"""
Train PyTorch CNN Model for Drowsiness Detection
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ============= CONFIGURATION =============
IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# =========================================

# ---------- CNN Model ----------
class DrowsinessCNN(nn.Module):
    """PyTorch CNN for drowsiness detection"""
    
    def __init__(self):
        super(DrowsinessCNN, self).__init__()
        
        # Convolutional layers
        self.conv_layers = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            # Conv Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            # Conv Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            # Conv Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        
        # Calculate input size for fully connected layers
        # After 4 MaxPool2d layers: 64 / 2^4 = 4
        self.fc_input_size = 256 * 4 * 4
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Linear(self.fc_input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()  # Binary classification: 0=Alert, 1=Drowsy
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc_layers(x)
        return x

# ---------- Custom Dataset ----------
class DrowsinessDataset(Dataset):
    """Custom dataset for loading images"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ---------- Load Data ----------
def load_data():
    """Load images and create train/val datasets"""
    
    alert_dir = 'data/raw/alert'
    drowsy_dir = 'data/raw/drowsy'
    
    # Get image paths and labels
    image_paths = []
    labels = []
    
    # Alert images (label = 0)
    for img_name in os.listdir(alert_dir):
        if img_name.endswith(('.jpg', '.png', '.jpeg')):
            image_paths.append(os.path.join(alert_dir, img_name))
            labels.append(0)
    
    # Drowsy images (label = 1)
    for img_name in os.listdir(drowsy_dir):
        if img_name.endswith(('.jpg', '.png', '.jpeg')):
            image_paths.append(os.path.join(drowsy_dir, img_name))
            labels.append(1)
    
    print(f"Alert images: {labels.count(0)}")
    print(f"Drowsy images: {labels.count(1)}")
    print(f"Total images: {len(image_paths)}")
    
    # Train/val split (80/20)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = DrowsinessDataset(train_paths, train_labels, train_transform)
    val_dataset = DrowsinessDataset(val_paths, val_labels, val_transform)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader

# ---------- Training Function ----------
def train_model():
    print("="*50)
    print("TRAINING PYTORCH CNN MODEL FOR DROWSINESS DETECTION")
    print("="*50)
    print(f"Device: {DEVICE}")
    
    # Load data
    train_loader, val_loader = load_data()
    
    # Check if enough data
    if len(train_loader.dataset) < 20:
        print("\n⚠️ Need more images! Please collect at least 100 per class.")
        print("Run: python collect_data.py")
        return
    
    # Initialize model
    model = DrowsinessCNN().to(DEVICE)
    print("\nModel Architecture:")
    print(model)
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    # Training history
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0
    
    print("\n🔴 Training started...\n")
    
    for epoch in range(EPOCHS):
        # ---------- Training Phase ----------
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            labels = labels.float().view(-1, 1)  # Reshape for BCELoss
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            predicted = (outputs > 0.5).float()
            train_correct += (predicted == labels).sum().item()
            train_total += labels.size(0)
        
        train_loss = train_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # ---------- Validation Phase ----------
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                labels = labels.float().view(-1, 1)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                predicted = (outputs > 0.5).float()
                val_correct += (predicted == labels).sum().item()
                val_total += labels.size(0)
        
        val_loss = val_loss / len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'models/saved_models/drowsiness_model.pth')
            print(f"  ✅ Best model saved! (Acc: {val_acc:.2f}%)")
        
        print("-" * 40)
    
    print(f"\n✅ Training complete! Best validation accuracy: {best_val_acc:.2f}%")
    
    # ---------- Plot Training History ----------
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_acc'], label='Train')
    plt.plot(history['val_acc'], label='Validation')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Validation')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history_pytorch.png')
    plt.show()
    
    return model

if __name__ == "__main__":
    # Create models directory
    os.makedirs('models/saved_models', exist_ok=True)
    train_model()