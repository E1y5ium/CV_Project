import torch
import torch.nn as nn
import timm

class Model(nn.Module):
    def __init__(self, backbone='vit_tiny_patch16_224', num_classes=2):
        super(Model, self).__init__()

        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        n_features = self.backbone.num_features

        self.type_head = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
        self.score_head = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.backbone(x)
        type_logits = self.type_head(features)
        structure_score = self.score_head(features)
        return type_logits, structure_score