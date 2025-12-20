import os
import torch
import torch.nn as nn
import torch.optim as optim
from accelerate import Accelerator
from config import Config  
from model import Model_hf 
from dataset import ImageJsonDataset, collate_fn 
from torch.utils.data import DataLoader
from tqdm import tqdm

def compute_class_weights_from_ratio(neg_to_pos: float, device):
    neg = float(neg_to_pos)
    pos = 1.0
    total = neg + pos
    w0 = total / (2.0 * neg) 
    w1 = total / (2.0 * pos)
    return torch.tensor([w0, w1], device=device, dtype=torch.float32)


def train(config, dataloader):
    accelerator = Accelerator()
    device = accelerator.device


    model = Model_hf(
        dino_name="facebook/dinov2-base",
        siglip_name="google/siglip-base-patch16-224",
        num_classes=2,
        mlp_dropout=getattr(config.train, "dropout", 0.2),
        freeze_backbones=getattr(config.train, "freeze_backbones", False),
        pool=getattr(config.train, "pool", "cls"),
    )

    class_weights = compute_class_weights_from_ratio(
        neg_to_pos=getattr(config.train, "neg_pos_ratio", 4.0),
        device=device,
    )
    criterion_cls = nn.CrossEntropyLoss(weight=class_weights)

    reg_loss = getattr(config.train, "reg_loss", "smoothl1").lower()
    if reg_loss == "mse":
        criterion_reg = nn.MSELoss()
    else:
        criterion_reg = nn.SmoothL1Loss(beta=getattr(config.train, "huber_beta", 0.5))

    lr = config.train.lr
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=getattr(config.train, "weight_decay", 0.01))

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    accelerator.print(
        f"Begin training | device={device} | distributed={accelerator.num_processes > 1} "
        f"| amp={accelerator.mixed_precision}"
    )

    lambda_reg = float(getattr(config.train, "lambda_reg", 1.0))

    for epoch in range(config.train.epochs):
        model.train()
        total_loss = 0.0
        total_cls = 0.0
        total_reg = 0.0

        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.train.epochs}"):
            pv_dino = batch["pixel_values_dino"].to(device, non_blocking=True)
            pv_siglip = batch["pixel_values_siglip"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            scores = batch["scores"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            out_type, out_score = model(pv_dino, pv_siglip)

            if out_score.ndim == 2 and out_score.size(-1) == 1:
                out_score = out_score.squeeze(-1)

            loss_cls = criterion_cls(out_type, labels)
            loss_reg = criterion_reg(out_score, scores)
            loss = loss_cls + lambda_reg * loss_reg

            accelerator.backward(loss)
            optimizer.step()

            total_loss += accelerator.gather_for_metrics(loss.detach()).mean().item()
            total_cls += accelerator.gather_for_metrics(loss_cls.detach()).mean().item()
            total_reg += accelerator.gather_for_metrics(loss_reg.detach()).mean().item()

        avg_loss = total_loss / len(dataloader)
        avg_cls = total_cls / len(dataloader)
        avg_reg = total_reg / len(dataloader)

        accelerator.print(
            f"Epoch [{epoch+1}/{config.train.epochs}] "
            f"loss={avg_loss:.4f} cls={avg_cls:.4f} reg={avg_reg:.4f} (lambda_reg={lambda_reg})"
        )

        if accelerator.is_main_process:
            os.makedirs(config.path.save_dir, exist_ok=True)
            unwrapped = accelerator.unwrap_model(model)
            save_path = os.path.join(config.path.save_dir, f"model_epoch_{epoch+1}.pth")
            torch.save(unwrapped.state_dict(), save_path)

    accelerator.wait_for_everyone()
    accelerator.print("Model saved")

def main():
    config = Config()
    dataset = ImageJsonDataset(data_dir=config.path.data_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=config.system.batch_size,
        shuffle=True,
        num_workers=config.system.num_workers,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn,
        drop_last=True,
    )

    train(config, dataloader)


if __name__ == "__main__":
    main()
