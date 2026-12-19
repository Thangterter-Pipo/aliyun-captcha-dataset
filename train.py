"""
Train GapCNN on Aliyun captcha dataset with corrected labels.
Usage: python train.py [--data aliyun_captcha_dataset] [--epochs 50] [--gpu]
"""
import argparse
import json
import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import zipfile
import shutil

class GapCNN(nn.Module):
    """CNN for gap position regression."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
    
    def forward(self, x):
        return self.fc(self.conv(x)).squeeze(-1)

class CaptchaDataset(Dataset):
    """Dataset for Aliyun captcha samples."""
    def __init__(self, labels, img_size=128):
        self.labels = labels
        self.img_size = img_size
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        item = self.labels[idx]
        bg_path = item["bg_image"]
        
        # Load and resize bg
        bg = Image.open(bg_path).convert("RGB")
        if bg.size != (self.img_size, self.img_size):
            bg = bg.resize((self.img_size, self.img_size), Image.LANCZOS)
        
        # Normalize to [0, 1]
        bg_array = np.array(bg).astype(np.float32) / 255.0
        bg_tensor = torch.tensor(bg_array).permute(2, 0, 1)
        
        # Label (normalize to [0, 1])
        label_x = item["target_point"]["x"]
        label_tensor = torch.tensor([label_x / 300.0], dtype=torch.float32)
        
        return bg_tensor, label_tensor

def evaluate(model, dataloader, device):
    """Evaluate model and return metrics."""
    model.eval()
    preds, targets = [], []
    
    with torch.no_grad():
        for bg, label in dataloader:
            bg = bg.to(device)
            pred = model(bg) * 300.0  # Denormalize
            preds.append(pred.cpu().numpy())
            targets.append(label.numpy() * 300.0)
    
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    
    mae = np.mean(np.abs(preds - targets))
    median_err = np.median(np.abs(preds - targets))
    acc_10px = np.mean(np.abs(preds - targets) <= 10) * 100
    acc_20px = np.mean(np.abs(preds - targets) <= 20) * 100
    
    return {
        "mae": mae,
        "median_err": median_err,
        "acc_10px": acc_10px,
        "acc_20px": acc_20px,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="aliyun_captcha_dataset", help="Dataset directory")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--img-size", type=int, default=128, help="Image size")
    parser.add_argument("--gpu", action="store_true", help="Use GPU")
    parser.add_argument("--output", default="gap_cnn_model.pt", help="Output model path")
    args = parser.parse_args()
    
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load labels
    labels_path = os.path.join(args.data, "labels.json")
    if not os.path.exists(labels_path):
        # Try extracting from zip
        zip_path = args.data + ".zip"
        if os.path.exists(zip_path):
            print(f"Extracting {zip_path}...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(".")
            args.data = args.data.replace(".zip", "")
        else:
            raise FileNotFoundError(f"Labels not found: {labels_path}")
    
    labels = json.load(open(labels_path))
    print(f"Loaded {len(labels)} samples")
    
    # Split train/val (80/20)
    np.random.seed(42)
    indices = np.random.permutation(len(labels))
    split = int(0.8 * len(labels))
    train_indices, val_indices = indices[:split], indices[split:]
    
    train_labels = [labels[i] for i in train_indices]
    val_labels = [labels[i] for i in val_indices]
    
    # Update paths to be relative to data directory
    for item in train_labels + val_labels:
        item["bg_image"] = os.path.join(args.data, item["bg_image"])
    
    print(f"Train: {len(train_labels)}, Val: {len(val_labels)}")
    
    # Create datasets
    train_dataset = CaptchaDataset(train_labels, args.img_size)
    val_dataset = CaptchaDataset(val_labels, args.img_size)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    # Model
    model = GapCNN().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    print(f"\nTraining for {args.epochs} epochs...")
    best_mae = float('inf')
    
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        
        for bg, label in train_loader:
            bg = bg.to(device)
            label = label.to(device)
            
            pred = model(bg)
            loss = criterion(pred, label)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Evaluate
        metrics = evaluate(model, val_loader, device)
        
        print(f"Epoch {epoch+1}/{args.epochs}: "
              f"train_loss={train_loss:.6f}, "
              f"val_MAE={metrics['mae']:.2f}px, "
              f"val_±10px={metrics['acc_10px']:.1f}%, "
              f"val_±20px={metrics['acc_20px']:.1f}%")
        
        # Save best model
        if metrics['mae'] < best_mae:
            best_mae = metrics['mae']
            torch.save({
                'model_state': model.state_dict(),
                'metrics': metrics,
                'epoch': epoch,
            }, args.output)
            print(f"  → Saved best model (MAE={best_mae:.2f}px)")
    
    print(f"\nTraining complete! Best model: {args.output} (MAE={best_mae:.2f}px)")
    print(f"Metrics: {json.dumps(metrics, indent=2)}")

if __name__ == "__main__":
    main()
