import argparse, time, json
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from model   import build_model
from dataset import make_dataloaders

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (out.argmax(1) == labels).sum().item()
        total      += len(labels)
    return total_loss / len(loader), correct / total

def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out  = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.item()
            correct    += (out.argmax(1) == labels).sum().item()
            total      += len(labels)
    return total_loss / len(loader), correct / total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="./data/Small Dataset")
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch",      type=int,   default=16)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--save",       default="./weights")
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}")
    Path(args.save).mkdir(parents=True, exist_ok=True)

    train_dl, val_dl, class_names = make_dataloaders(args.data, args.batch)

    with open(Path(args.save) / "classes.json", "w") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    model     = build_model(device, args.pretrained)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_acc = 0.0
    print(f"\n{'Эпох':>5} {'Loss tr':>9} {'Acc tr':>8} {'Loss val':>10} {'Acc val':>9} {'Время':>7}")
    print("-"*55)

    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        tr_loss, tr_acc   = train_one_epoch(model, train_dl, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_dl, criterion, device)
        scheduler.step()
        print(f"{epoch:>5} {tr_loss:>9.4f} {tr_acc:>7.1%} {val_loss:>10.4f} {val_acc:>8.1%} {time.time()-t0:>6.1f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch":       epoch,
                "model":       model.state_dict(),
                "class_names": class_names,
                "val_acc":     best_acc,
            }, Path(args.save) / "best_model.pth")
            print(f"  ✓ Сохранено (acc={best_acc:.1%})")

    print(f"\nГотово! Лучшая точность: {best_acc:.1%}")

if __name__ == "__main__":
    main()
