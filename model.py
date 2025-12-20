import torch
import torch.nn as nn
from transformers import AutoModel


def _make_mlp(in_dim: int, hidden_dims, out_dim: int, dropout=0.2, final_act: nn.Module | None = None):
    layers = []
    prev = in_dim
    for h in hidden_dims:
        layers += [
            nn.Linear(prev, h),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    if final_act is not None:
        layers.append(final_act)
    return nn.Sequential(*layers)


class Model_hf(nn.Module):
    """
    geometry backbone: DINO(v2)
    semantic backbone: SigLIP
    concat([geo_feat, sem_feat]) -> heads

    Outputs:
      - type_logits: (B, num_classes)
      - structure_score: (B, 1) in [0,1] 
    """
    def __init__(
        self,
        dino_name: str = "facebook/dinov2-base",
        siglip_name: str = "google/siglip-base-patch16-224",
        num_classes: int = 2,
        mlp_dropout: float = 0.2,
        freeze_backbones: bool = False,
        pool: str = "cls",  # "cls" or "mean"
    ):
        super().__init__()

        self.backbone_geometry = AutoModel.from_pretrained(dino_name)
        self.backbone_semantic = AutoModel.from_pretrained(siglip_name)
        self.backbone_semantic = self.backbone_semantic.vision_model 

        self.pool = pool.lower()
        assert self.pool in ["cls", "mean"], "pool must be 'cls' or 'mean'"

        # hidden size
        geo_dim = getattr(self.backbone_geometry.config, "hidden_size", None)
        sem_dim = getattr(self.backbone_semantic.config, "hidden_size", None)
        if geo_dim is None or sem_dim is None:
            raise ValueError("Cannot infer hidden_size from backbone config. Check model names.")

        fused_dim = geo_dim + sem_dim

        self.type_head = _make_mlp(
            in_dim=fused_dim,
            hidden_dims=[1024, 512, 256],
            out_dim=num_classes,
            dropout=mlp_dropout,
            final_act=None
        )

        self.score_head = _make_mlp(
            in_dim=fused_dim,
            hidden_dims=[1024, 512, 256, 128],
            out_dim=1,
            dropout=mlp_dropout,
            final_act=None
        )

        if freeze_backbones:
            self.freeze_backbones()

    def freeze_backbones(self):
        for p in self.backbone_geometry.parameters():
            p.requires_grad = False
        for p in self.backbone_semantic.parameters():
            p.requires_grad = False

    def unfreeze_backbones(self):
        for p in self.backbone_geometry.parameters():
            p.requires_grad = True
        for p in self.backbone_semantic.parameters():
            p.requires_grad = True
    
    @torch.no_grad()
    def _infer_dim(self, backbone, image_size=224):
        backbone.eval()
        device = next(backbone.parameters()).device
        dummy = torch.zeros(1, 3, image_size, image_size, device=device)

        out = backbone(pixel_values=dummy)

        # 最常见：last_hidden_state: (B, L, C)
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state.shape[-1]

        # 有些模型返回 pooler_output: (B, C)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output.shape[-1]

        # 兜底：找第一个 tensor
        for v in out.__dict__.values():
            if torch.is_tensor(v):
                return v.shape[-1]

        raise ValueError("Cannot infer feature dim from backbone outputs.")


    @staticmethod
    def _pool_features(last_hidden_state: torch.Tensor, pool: str):
        """
        last_hidden_state: (B, L, C)
        - cls: take token 0
        - mean: average over tokens
        """
        if pool == "cls":
            return last_hidden_state[:, 0]              # (B, C)
        else:
            return last_hidden_state.mean(dim=1)        # (B, C)

    def forward(self, pixel_values_dino: torch.Tensor, pixel_values_siglip: torch.Tensor):
        geo_out = self.backbone_geometry(pixel_values=pixel_values_dino)
        geo_feat = self._pool_features(geo_out.last_hidden_state, self.pool)

        sem_out = self.backbone_semantic(pixel_values=pixel_values_siglip)
        sem_feat = self._pool_features(sem_out.last_hidden_state, self.pool)

        fused = torch.cat([geo_feat, sem_feat], dim=-1)
        type_logits = self.type_head(fused)
        structure_score = self.score_head(fused)
        return type_logits, structure_score
