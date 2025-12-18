import argparse
import torch
import json
import yaml
from torch.utils.data import DataLoader
from torchvision import transforms
from model import Model
from dataset import ImageJsonDataset
from train import train
from test import test

class ConfigNode(argparse.Namespace):
    def __init__(self, d):
        for k, v in d.items():
            if isinstance(v, dict):
                v = ConfigNode(v)
            self.__setattr__(k, v)

def load_config(config_path):
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    return ConfigNode(config_dict)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    args_cmd = parser.parse_args()

    config = load_config(args_cmd.config)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = ImageJsonDataset(config.path.img_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=config.train.batch_size, shuffle=True)
    
    model = Model(config.model.backbone, config.model.num_classes)

    if config.mode == "train":
        train(model, dataloader, config)
    else:
        test(model, config, transform)
    

if __name__ == "__main__":
    main()