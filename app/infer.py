from __future__ import annotations

import hashlib
from io import BytesIO

import torch
from PIL import Image
from torchvision import transforms

from app.labels import CLASS_TO_HOURS, CLASS_TO_SCORE, load_descriptions, pick_description
from app.model import load_checkpoint


class FreshnessPredictor:
    def __init__(self, model_path: str, labels_path: str = "labels_description.json") -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.idx_to_class = load_checkpoint(model_path, self.device)
        self.descriptions = load_descriptions(labels_path)
        self.tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )

    def predict(self, image_bytes: bytes) -> dict:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        x = self.tf(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)
            conf, idx = torch.max(probs, dim=1)

        label = self.idx_to_class[int(idx.item())]
        confidence = float(conf.item())
        freshness_score = CLASS_TO_SCORE.get(label, 0)
        stage_hours = CLASS_TO_HOURS.get(label, "unknown")
        img_hash = hashlib.sha256(image_bytes).hexdigest()
        description = pick_description(label, self.descriptions, seed=int(img_hash[:8], 16))

        return {
            "predicted_label": label,
            "confidence": round(confidence, 4),
            "freshness_score": freshness_score,
            "stage_hours": stage_hours,
            "description": description,
            "image_sha256": img_hash,
        }
