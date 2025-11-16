import argparse, os, torch, numpy as np
from torch.utils.data import DataLoader
from segmentation.dataset import SegmentationDataset
from segmentation.model import UNet
import torch.nn as nn, torch.optim as optim
from tqdm import tqdm

def dice_coef(pred, target, eps=1e-6):
    num_classes = pred.shape[1]
    target_onehot = torch.nn.functional.one_hot(target, num_classes).permute(0,3,1,2).float()
    dices = []
    for c in range(num_classes):
        p = pred[:,c].contiguous().view(-1)
        t = target_onehot[:,c].contiguous().view(-1)
        inter = (p*t).sum()
        dices.append((2*inter + eps) / (p.sum() + t.sum() + eps))
    return sum(dices)/len(dices)

def train_epoch(model, loader, opt, device, criterion):
    model.train()
    running = 0.0
    for imgs, masks, _ in tqdm(loader, desc='train', leave=False):
        imgs = imgs.to(device); masks = masks.to(device)
        opt.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        probs = torch.softmax(logits, dim=1)
        d = dice_coef(probs, masks)
        total = loss + (1.0 - d)
        total.backward(); opt.step()
        running += total.item() * imgs.size(0)
    return running / len(loader.dataset)

def validate(model, loader, device, criterion):
    model.eval(); running=0.0; dices=[]
    with torch.no_grad():
        for imgs, masks, _ in tqdm(loader, desc='val', leave=False):
            imgs=imgs.to(device); masks=masks.to(device)
            logits = model(imgs)
            loss = criterion(logits, masks)
            probs = torch.softmax(logits, dim=1)
            d = dice_coef(probs, masks)
            running += loss.item() * imgs.size(0)
            dices.append(d.item())
    return running/len(loader.dataset), np.mean(dices)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--save-dir', default='checkpoints/seg')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    images_dir = os.path.join(args.data_root, 'images')
    masks_dir = os.path.join(args.data_root, 'masks')
    os.makedirs(args.save_dir, exist_ok=True)

    all_images = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg','.png'))])
    split = int(0.8 * len(all_images))
    train_list = all_images[:split]; val_list = all_images[split:]

    train_ds = SegmentationDataset(images_dir, masks_dir, training=True)
    val_ds = SegmentationDataset(images_dir, masks_dir, training=False)
    train_ds.images = train_list; val_ds.images = val_list

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=max(1,args.batch_size//2), shuffle=False, num_workers=2)

    device = torch.device(args.device)
    model = UNet(n_channels=3, n_classes=3).to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best = 0.0
    for epoch in range(args.epochs):
        tr = train_epoch(model, train_loader, opt, device, criterion)
        val_loss, val_dice = validate(model, val_loader, device, criterion)
        print(f"Epoch {epoch+1}/{args.epochs} Train:{tr:.4f} ValLoss:{val_loss:.4f} ValDice:{val_dice:.4f}")
        if val_dice > best:
            best = val_dice
            torch.save({'model_state': model.state_dict(), 'epoch': epoch+1}, os.path.join(args.save_dir, 'best.pth'))
            print('Saved best.')

if __name__ == '__main__':
    main()
