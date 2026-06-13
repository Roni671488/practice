from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import torch

IMG_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD  = (0.229, 0.224, 0.225)

def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

def make_dataloaders(data_dir, batch_size=16, val_split=0.2):
    full_ds = datasets.ImageFolder(data_dir, transform=get_transforms(False))
    class_names = full_ds.classes
    n       = len(full_ds)
    n_val   = max(1, int(n * val_split))
    n_train = n - n_val

    train_idx, val_idx = random_split(
        range(n), [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    train_ds = datasets.ImageFolder(data_dir, transform=get_transforms(True))
    val_ds   = datasets.ImageFolder(data_dir, transform=get_transforms(False))
    train_ds = torch.utils.data.Subset(train_ds, train_idx.indices)
    val_ds   = torch.utils.data.Subset(val_ds,   val_idx.indices)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Классов: {len(class_names)}")
    print(f"Фото: {n} → обучение: {n_train} / валидация: {n_val}")
    print(f"Классы: {class_names}")
    return train_dl, val_dl, class_names

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "./data/Small Dataset"
    train_dl, val_dl, classes = make_dataloaders(data_dir, batch_size=8)
    imgs, labels = next(iter(train_dl))
    print(f"Батч: {imgs.shape}  labels: {labels.tolist()}")
    print("dataset.py — OK")
