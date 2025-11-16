import argparse, os, torch, numpy as np
from torch.utils.data import DataLoader
from classification.dataset import SignClassificationDataset
from classification.model import get_resnet50
import torch.nn as nn, torch.optim as optim
from tqdm import tqdm

def train_epoch(model, loader, opt, device, criterion):
    model.train(); running=0.0
    for imgs, labels, _ in tqdm(loader, desc='train', leave=False):
        imgs = imgs.to(device); labels = labels.to(device)
        opt.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward(); opt.step()
        running += loss.item() * imgs.size(0)
    return running / len(loader.dataset)

def validate(model, loader, device, criterion):
    model.eval(); running=0.0; correct=0
    with torch.no_grad():
        for imgs, labels, _ in tqdm(loader, desc='val', leave=False):
            imgs = imgs.to(device); labels = labels.to(device)
            logits = model(imgs)
            loss = criterion(logits, labels)
            running += loss.item() * imgs.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds==labels).sum().item()
    return running/len(loader.dataset), correct/len(loader.dataset)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--crops-dir', required=True)
    parser.add_argument('--classes', required=True, help='comma separated class folders e.g. E2,P,NoStop')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--save-dir', default='checkpoints/cls')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    classes = args.classes.split(',')
    ds = SignClassificationDataset(args.crops_dir, classes, training=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    device = torch.device(args.device)
    model = get_resnet50(len(classes), pretrained=True).to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0
    for epoch in range(args.epochs):
        tr = train_epoch(model, loader, opt, device, criterion)
        val_loss, val_acc = validate(model, loader, device, criterion)
        print(f"Epoch {epoch+1}/{args.epochs} Train:{tr:.4f} ValLoss:{val_loss:.4f} ValAcc:{val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(args.save_dir, exist_ok=True)
            torch.save({'model_state': model.state_dict(), 'epoch': epoch+1, 'classes': classes}, os.path.join(args.save_dir, 'best.pth'))
            print('Saved best.')
if __name__ == '__main__':
    main()
