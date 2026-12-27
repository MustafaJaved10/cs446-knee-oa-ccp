"""
CS446 Member 3 Gate 6: Grad-CAM explanation.

WHAT:
    Grad-CAM makes a heatmap showing which image regions most influenced
    the CNN prediction for a KL grade.

WHY:
    Accuracy alone is not enough. We must check whether the model looks
    at knee joint/bone regions or at borders, text and artifacts.
    This honesty check is important for report and viva.

PRACTICE MODE:
    Briefly trains custom CNN on synthetic images and saves one heatmap.
        python neural/gradcam.py --epochs 5 --output gradcam_practice.png

REAL MODE LATER:
    Load trained checkpoint and one real X-ray:
        python neural/gradcam.py --architecture resnet18 \
            --checkpoint resnet18_best.pt --image knee.png \
            --output gradcam_knee.png

IMPORTANT:
    Grad-CAM shows influence, not proof of medical correctness.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from custom_cnn import (
    CustomCNN,
    PracticeImageDataset,
    class_weights,
    labels_from_dataset,
    set_seed,
)
from resnet18_finetune import ResNet18KL


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(
            self._save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(
            self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor, target_grade=None):
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted = int(torch.argmax(probabilities).item())
        grade = predicted if target_grade is None else target_grade

        logits[0, grade].backward()

        # Weight each feature map by its average gradient.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        cam = torch.relu(cam).cpu().numpy()

        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, predicted, probabilities.detach().cpu().numpy()

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def save_overlay(image_array, cam, output_path):
    """Save grayscale image with red Grad-CAM overlay as PNG."""
    height, width = image_array.shape
    cam_image = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (width, height), Image.BILINEAR)
    cam_resized = np.asarray(cam_image).astype(np.float32) / 255.0

    base = np.stack([image_array] * 3, axis=-1).astype(np.float32)
    red = np.zeros_like(base)
    red[..., 0] = 255.0
    alpha = (0.55 * cam_resized)[..., None]
    overlay = base * (1 - alpha) + red * alpha

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(output_path)
    print(f"Grad-CAM saved: {output_path}")


def train_practice_model(epochs, device):
    train_ds = PracticeImageDataset("train", 60, 64)
    loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    labels = labels_from_dataset(train_ds)
    model = CustomCNN().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(labels, device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        for X_batch, y_batch, _ in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        print(f"Practice CNN epoch {epoch}/{epochs} done")
    return model, train_ds


def load_real_image(path, image_size):
    image = Image.open(path).convert("L").resize((image_size, image_size))
    array = np.asarray(image).astype(np.float32)
    tensor = torch.from_numpy(array / 255.0).unsqueeze(0).unsqueeze(0)
    return tensor, array


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=["custom", "resnet18"],
                        default="custom")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--target-grade", type=int, default=None)
    parser.add_argument("--output", type=str, default="gradcam_output.png")
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CS446 Member 3 Gate 6 - Grad-CAM")
    print(f"Device: {device}")
    print(f"Architecture: {args.architecture}")

    if args.checkpoint:
        if not args.image:
            raise ValueError("Checkpoint mode needs --image")
        model = (CustomCNN() if args.architecture == "custom"
                 else ResNet18KL(pretrained=False)).to(device)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state)
        image_tensor, image_array = load_real_image(
            args.image, args.image_size)
        print(f"Checkpoint loaded: {args.checkpoint}")
        print(f"Image loaded: {args.image}")
    else:
        if args.architecture != "custom":
            raise ValueError("Practice mode uses custom CNN")
        print("Using synthetic practice image. This is NOT a knee result.")
        model, train_ds = train_practice_model(args.epochs, device)
        # First KL3 practice image: 60 images per grade, grade 3 starts 180.
        image, true_grade, image_id = train_ds[180]
        image_tensor = image.unsqueeze(0)
        image_array = (image.squeeze(0).numpy() * 255).astype(np.float32)
        print(f"Practice image: {image_id}, true grade KL{true_grade}")

    target_layer = (model.block3 if args.architecture == "custom"
                    else model.backbone.layer4[-1])
    gradcam = GradCAM(model, target_layer)
    try:
        cam, predicted, probabilities = gradcam.generate(
            image_tensor.to(device), args.target_grade)
    finally:
        gradcam.close()

    print(f"Predicted grade: KL{predicted}")
    print("Probabilities: " + ", ".join(
        f"KL{g}={probabilities[g]:.4f}" for g in range(5)))
    print(f"Heatmap shape: {cam.shape}, max={cam.max():.4f}")
    save_overlay(image_array, cam, args.output)
    print("\nGate 6 success means Grad-CAM heatmap was generated.")
    print("For real X-rays, honestly check joint/bone focus vs artifacts.")


if __name__ == "__main__":
    main()