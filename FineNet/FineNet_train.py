"""FineNet training in paper "Robust Minutiae Extractor: Integrating Deep Networks and Fingerprint Domain Knowledge" at ICB 2018
  https://arxiv.org/pdf/1712.09401.pdf

  If you use whole or partial function in this code, please cite paper:

  @inproceedings{Nguyen_MinutiaeNet,
    author    = {Dinh-Luan Nguyen and Kai Cao and Anil K. Jain},
    title     = {Robust Minutiae Extractor: Integrating Deep Networks and Fingerprint Domain Knowledge},
    booktitle = {The 11th International Conference on Biometrics, 2018},
    year      = {2018},
    }
"""

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../CoarseNet'))

import argparse
import numpy as np
from datetime import datetime
from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from FineNet_model import FineNet, FineNetmodel, plot_confusion_matrix

parser = argparse.ArgumentParser(description='FineNet training')
parser.add_argument('--lr',         type=float, default=5e-3)
parser.add_argument('--epochs',     type=int,   default=200)
parser.add_argument('--batch_size', type=int,   default=32)
parser.add_argument('--num_classes',type=int,   default=2)
parser.add_argument('--gpu',        type=str,   default='0')
parser.add_argument('--pretrained', type=str,   default='../Models/FineNet.h5')
parser.add_argument('--train_path', type=str,   default='../Dataset/train/')
parser.add_argument('--val_path',   type=str,   default='../Dataset/validate/')
parser.add_argument('--output_dir', type=str,   default=None)
args = parser.parse_args()

if args.gpu == 'cpu':
    device = torch.device('cpu')
else:
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

output_dir = args.output_dir or '../output_FineNet/' + datetime.now().strftime('%Y%m%d-%H%M%S')
os.makedirs(output_dir, exist_ok=True)


def lr_schedule(epoch):
    lr = args.lr
    if epoch > 180:
        lr *= 0.5e-3
    elif epoch > 150:
        lr *= 1e-3
    elif epoch > 60:
        lr *= 5e-2
    elif epoch > 30:
        lr *= 5e-1
    return lr


# ---- Data loading ----
# Original training used [0, 255] pixel values (no rescale in ImageDataGenerator).
# We replicate that here by NOT dividing by 255.
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(180),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomAffine(degrees=0, translate=(0.5, 0.5)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x * 255.0),  # keep [0, 255] range for consistency with pretrained weights
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x * 255.0),
])

train_dataset = datasets.ImageFolder(args.train_path, transform=train_transform)
val_dataset   = datasets.ImageFolder(args.val_path,   transform=val_transform)

# Enforce class order: 0=minu, 1=non_minu (matching original training)
assert train_dataset.class_to_idx.get('minu', None) is not None, \
    "Expected 'minu' and 'non_minu' subdirs in train_path"

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,  num_workers=4)
val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False, num_workers=4)

print(f"Train: {len(train_dataset)} samples | Val: {len(val_dataset)} samples")
print(f"Class map: {train_dataset.class_to_idx}")

# ---- Model ----
model = FineNetmodel(num_classes=args.num_classes, pretrained_path=args.pretrained)
model.to(device)

criterion = nn.CrossEntropyLoss()

def make_optimizer(lr):
    return optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)

optimizer = make_optimizer(lr_schedule(0))


# ---- Training loop ----
best_val_acc = 0.0

for epoch in range(args.epochs):
    # Update lr
    for g in optimizer.param_groups:
        g['lr'] = lr_schedule(epoch)

    # Train
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.9)
        optimizer.step()
        train_loss   += loss.item() * images.size(0)
        pred          = outputs.argmax(dim=1)
        train_correct += (pred == labels).sum().item()
        train_total   += images.size(0)

    # Validate
    model.eval()
    val_correct, val_total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            pred = outputs.argmax(dim=1)
            val_correct += (pred == labels).sum().item()
            val_total   += images.size(0)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    train_acc = train_correct / train_total if train_total > 0 else 0
    val_acc   = val_correct   / val_total   if val_total   > 0 else 0

    print(f"Epoch {epoch+1}/{args.epochs} | lr={lr_schedule(epoch):.6f} | "
          f"train_loss={train_loss/train_total:.4f} | train_acc={train_acc:.4f} | val_acc={val_acc:.4f}")

    # Save best model
    if val_acc >= best_val_acc:
        best_val_acc = val_acc
        save_path = os.path.join(output_dir, f'FineNet_best.pt')
        torch.save(model.state_dict(), save_path)
        print(f"  Saved best model (val_acc={val_acc:.4f}) → {save_path}")

    # Periodic checkpoint
    if (epoch + 1) % 10 == 0:
        ckpt = os.path.join(output_dir, f'FineNet_epoch{epoch+1:03d}.pt')
        torch.save(model.state_dict(), ckpt)


# ---- Final evaluation ----
print(f"\nBest val accuracy: {best_val_acc:.4f}")

cm = confusion_matrix(all_labels, all_preds)
cm_labels = [k for k, v in sorted(val_dataset.class_to_idx.items(), key=lambda x: x[1])]
plot_confusion_matrix(cm, cm_labels, title='Confusion Matrix')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
print(f"Saved confusion matrix → {os.path.join(output_dir, 'confusion_matrix.png')}")
