import argparse, json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from model   import build_model, predict
from dataset import IMG_SIZE, MEAN, STD

def load_image(path, device):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0).to(device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",   required=True)
    parser.add_argument("--weights", default="./weights/best_model.pth")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt   = torch.load(args.weights, map_location=device)
    class_names = ckpt["class_names"]

    model = build_model(device, pretrained=False)
    model.load_state_dict(ckpt["model"])

    tensor = load_image(args.image, device)
    result = predict(model, tensor, class_names)

    print(f"\nФото: {args.image}")
    status = "ЗДОРОВ" if result["class"] == "Healthy" else f"БОЛЕН — {result['class']}"
    icon   = "✅" if result["class"] == "Healthy" else "❌"
    print(f"Статус: {icon} {status}")
    print(f"Уверенность: {result['confidence']:.1%}")
    print(f"Вероятность здоровья: {result['healthy']:.1%}")
    print(f"\nВсе классы:")
    for item in result["all"]:
        bar = "█" * int(item["prob"] * 30)
        print(f"  {item['class']:15s} {item['prob']:5.1%}  {bar}")

if __name__ == "__main__":
    main()
