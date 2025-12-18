import torch
import torch.nn as nn
import torch.optim as optim
import os
from model import Model

def train(model, dataloader, config):
    device = torch.device(config.system.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    criterion_cls = nn.CrossEntropyLoss()
    criterion_reg = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.train.lr)

    print(f"Begin trainning, device: {device}")
    for epoch in range(config.train.epochs):
        model.train()
        total_loss = 0
        for images, labels, scores in dataloader:
            images, labels, scores = images.to(device), labels.to(device), scores.to(device)
            
            optimizer.zero_grad()
            out_type, out_score = model(images)
            
            loss_cls = criterion_cls(out_type, labels)
            loss_reg = criterion_reg(out_score, scores)
            
            loss = loss_cls + loss_reg 
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{config.train.epochs}], Loss: {total_loss/len(dataloader):.4f}")

    if not os.path.exists(config.path.save_dir):
        os.makedirs(config.path.save_dir)
    torch.save(model.state_dict(), f"{config.path.save_dir}/model_final.pth")
    print("Model saved")