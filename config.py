# config.py
from dataclasses import dataclass

@dataclass
class TrainConfig:
    lr: float = 1e-4
    epochs: int = 10
    weight_decay: float = 0.01
    dropout: float = 0.2
    neg_pos_ratio: float = 4.0   
    lambda_reg: float = 1.0  
    reg_loss: str = "smoothl1"
    huber_beta: float = 0.5
    freeze_backbones: bool = True 
    pool: str = "cls"

@dataclass
class PathConfig:
    data_dir: str = "/home/v-huizliang/cv_project/gpt_analysis_v0/image_analysis_results"
    save_dir: str = "./checkpoints"

@dataclass
class SystemConfig:
    num_workers: int = 8
    batch_size: int = 512

@dataclass
class Config:
    train: TrainConfig = TrainConfig()
    path: PathConfig = PathConfig()
    system: SystemConfig = SystemConfig()

