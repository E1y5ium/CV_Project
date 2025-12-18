from torch.utils.data import Dataset
from PIL import Image
import glob
import os
import json
import torch


class ImageJsonDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.json_files = glob.glob(os.path.join(data_dir, "*.json"))
        self.type_map = {"photo": 1, "other": 0}

    def __len__(self):
        return len(self.json_files)

    def __getitem__(self, idx):
        json_path = self.json_files[idx]
        with open(json_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        
        img_path = json_path.replace(".json", ".jpg")
        if not os.path.exists(img_path):
            img_path = json_path.replace(".json", ".png")

        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        raw_type = meta.get('image_type', '')
        label = 1 if raw_type == "real_photo" else 0
        
        score_bool = meta.get('good_spatial_structure', False)
        score = 1.0 if score_bool else 0.0
        
        return image, torch.tensor(label), torch.tensor([score], dtype=torch.float32)