import torch
import torch.nn as nn
from torchvision import models

CLASSES = ["Black Rot", "ESCA", "Healthy", "Leaf Blight"]

def build_model(device="cpu", pretrained=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model   = models.efficientnet_b0(weights=weights)
    in_f    = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_f, len(CLASSES))
    return model.to(device)

def predict(model, image_tensor, class_names=CLASSES):
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(image_tensor), dim=1)[0]
    top_v, top_i = torch.topk(probs, k=len(class_names))
    return {
        "class":      class_names[top_i[0].item()],
        "confidence": round(top_v[0].item(), 4),
        "healthy":    round(probs[class_names.index("Healthy")].item(), 4),
        "all": [{"class": class_names[i.item()], "prob": round(v.item(), 4)}
                for v, i in zip(top_v, top_i)],
    }

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = build_model(device, pretrained=False)
    print(f"Параметров: {sum(p.numel() for p in model.parameters()):,}")
    dummy  = torch.rand(1, 3, 224, 224).to(device)
    result = predict(model, dummy)
    print(f"Предсказание: {result['class']} ({result['confidence']:.1%})")
    print("model.py — OK")
