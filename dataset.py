from torch.utils.data import Dataset
from PIL import Image
import json
import torch
from pathlib import Path
import cv2
from transformers import AutoImageProcessor


class ImageJsonDataset(Dataset):
    def __init__(self, data_dir: str, max_retry: int = 20):
        self.base_path = data_dir
        all_rank_dirs = list(Path(self.base_path).glob("rank_*/"))
        self.overall_image_dirs = []
        for d in all_rank_dirs:
            self.overall_image_dirs.extend(list(d.glob("*/")))

        self.proc_dino = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.proc_siglip = AutoImageProcessor.from_pretrained("google/siglip-base-patch16-224")

        self.max_retry = max_retry

    def __len__(self):
        return len(self.overall_image_dirs)

    def _load_one(self, img_dir: Path):
        with open(img_dir / "analysis.json", "r") as f:
            analysis = json.load(f)
        with open(img_dir / "spatial_score.json", "r") as f:
            spatial_score_data = json.load(f)

        label = 1 if analysis.get("image_type", "") == "real_photo" else 0

        score = spatial_score_data.get("score", None)
        if score is None:
            raise ValueError(f"Missing 'score' in {img_dir}/spatial_score.json")

        img_path = img_dir / "image.jpg"
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise ValueError(f"Cannot read image: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        image_pil_224 = img_pil.resize((224, 224))

        pv_dino = self.proc_dino(images=image_pil_224, return_tensors="pt")["pixel_values"].squeeze(0)
        pv_siglip = self.proc_siglip(images=image_pil_224, return_tensors="pt")["pixel_values"].squeeze(0)

        return (
            pv_dino,
            pv_siglip,
            torch.tensor(label, dtype=torch.long),
            torch.tensor(float(score), dtype=torch.float32),
        )

    def __getitem__(self, idx):
        for k in range(self.max_retry):
            real_idx = (idx + k) % len(self.overall_image_dirs)
            img_dir = self.overall_image_dirs[real_idx]
            try:
                return self._load_one(img_dir)
            except Exception as e:
                continue

        raise RuntimeError(f"Failed to load sample after {self.max_retry} retries. Last idx={idx}")


def collate_fn(batch):
    pv_dino, pv_siglip, labels, scores = zip(*batch)
    return {
        "pixel_values_dino": torch.stack(pv_dino, dim=0),
        "pixel_values_siglip": torch.stack(pv_siglip, dim=0),
        "labels": torch.stack(labels, dim=0),
        "scores": torch.stack(scores, dim=0),
    }
