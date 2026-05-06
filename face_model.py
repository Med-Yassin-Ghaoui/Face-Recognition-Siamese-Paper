import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


class ModelLoadError(RuntimeError):
    """Raised when the trained checkpoint cannot be loaded safely."""


class EmbeddingNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=10)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=7)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)

        self.conv3 = nn.Conv2d(128, 128, kernel_size=4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=4)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(256 * 6 * 6, 4096)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.pool1(x)

        x = self.relu(self.conv2(x))
        x = self.pool2(x)

        x = self.relu(self.conv3(x))
        x = self.pool3(x)

        x = self.relu(self.conv4(x))

        x = self.flatten(x)
        x = self.sigmoid(self.fc1(x))
        return x


class SiameseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = EmbeddingNetwork()
        self.classifier = nn.Sequential(
            nn.Linear(4096, 1),
            nn.Sigmoid(),
        )

    def forward(self, input_image: torch.Tensor, validation_image: torch.Tensor) -> torch.Tensor:
        input_embedding = self.embedding(input_image)
        validation_embedding = self.embedding(validation_image)
        distance = torch.abs(input_embedding - validation_embedding)
        return self.classifier(distance)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Match notebook training input size and scaling.
_preprocess = transforms.Compose(
    [
        transforms.Resize((100, 100)),
        transforms.ToTensor(),
    ]
)


def preprocess_pil_image(image: Image.Image, device: torch.device) -> torch.Tensor:
    image = image.convert("RGB")
    tensor = _preprocess(image).unsqueeze(0).to(device)
    return tensor


def load_model(checkpoint_path: str, device: torch.device) -> SiameseModel:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except Exception as ex:
        raise ModelLoadError(
            f"Unable to read checkpoint at '{checkpoint_path}'."
        ) from ex

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise ModelLoadError(
            "Checkpoint format is invalid. Expected a state-dict dictionary."
        )

    model = SiameseModel().to(device)
    try:
        # strict=True ensures we fail on any mismatch instead of silently using random weights.
        model.load_state_dict(state_dict, strict=True)
    except Exception as ex:
        raise ModelLoadError(
            "Checkpoint weights are incompatible with the model architecture."
        ) from ex

    model.eval()
    return model


@torch.no_grad()
def compute_embedding(model: SiameseModel, image: Image.Image, device: torch.device) -> torch.Tensor:
    x = preprocess_pil_image(image, device)
    emb = model.embedding(x)
    return F.normalize(emb, p=2, dim=1).squeeze(0).cpu()


@torch.no_grad()
def cosine_similarity(emb_a: torch.Tensor, emb_b: torch.Tensor) -> float:
    score = F.cosine_similarity(emb_a.unsqueeze(0), emb_b.unsqueeze(0)).item()
    return float(score)


def load_templates(db_path: str) -> Dict[str, torch.Tensor]:
    if not os.path.exists(db_path):
        return {}

    data = torch.load(db_path, map_location="cpu")
    if not isinstance(data, dict):
        return {}

    cleaned: Dict[str, torch.Tensor] = {}
    for name, tensor in data.items():
        if isinstance(name, str) and torch.is_tensor(tensor):
            cleaned[name] = tensor.float().cpu()
    return cleaned


def save_templates(db_path: str, templates: Dict[str, torch.Tensor]) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    torch.save(templates, db_path)
