from __future__ import annotations
from typing import Optional, Tuple, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pytorch_lightning as pl
from torch_geometric.nn.models import AttentiveFP
from torch_geometric.data import Data


# ----------------------------
# Simple MLP head for regression (plain nn.Module)
# ----------------------------
class RegressionHead(nn.Module):
    def __init__(self, n_prop: int, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(normalized_shape=dim)
        self.fc1 = nn.Linear(dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, n_prop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x  # [B, n_prop]


# ----------------------------
# Shared AttentiveFP model (one encoder, one multi-output head)
# ----------------------------
class AttentiveFPModel(pl.LightningModule):
    def __init__(
        self,
        props,
        in_channels: int = 39,   # fixed featurisation
        edge_dim: int = 11,      # fixed featurisation
        hidden_channels: int = 64,
        out_channels: int = 128,
        num_layers: int = 2,
        num_timesteps: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.props = list(props)
        self.n_prop = len(self.props)

        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_timesteps = num_timesteps
        self.dropout = dropout

        # Optimiser/scheduler config (training script should set self.optim from params.yaml)
        self.optim: Optional[Dict] = None

        # Flag to optionally emit embeddings in predict_step
        self.emit_embeddings = False

        # Encoder (AttentiveFP)
        self.encoder = AttentiveFP(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            edge_dim=edge_dim,
            num_layers=num_layers,
            num_timesteps=num_timesteps,
            dropout=dropout,
        )
        self.embedding_dim = out_channels

        # Multi-output regression head
        self.head = RegressionHead(n_prop=self.n_prop, dim=out_channels)

        # Loss + metrics
        self.criterion = nn.HuberLoss()     # reduction='mean'
        self.criterion_mae = nn.L1Loss()
        self.criterion_mse = nn.MSELoss()

    # ----- optimiser / scheduler (config-driven) -----
    def configure_optimizers(self):
        cfg = self.optim or {}
        algo = (cfg.get("name") or cfg.get("algorithm") or "adamw").lower()
        lr = float(cfg.get("lr", 3e-4))
        wd = float(cfg.get("weight_decay", 1e-4))
        betas = tuple(cfg.get("betas", (0.9, 0.999)))
        eps = float(cfg.get("eps", 1e-8))

        if algo == "adam":
            opt = optim.Adam(self.parameters(), lr=lr, betas=betas, eps=eps)
        else:
            opt = optim.AdamW(self.parameters(), lr=lr, weight_decay=wd, betas=betas, eps=eps)

        sch_cfg = cfg.get("scheduler")
        if not sch_cfg:
            return opt

        name = (sch_cfg.get("name") or "plateau").lower()
        if name == "plateau":
            from torch.optim.lr_scheduler import ReduceLROnPlateau
            scheduler = ReduceLROnPlateau(
                opt,
                mode=sch_cfg.get("mode", "min"),
                factor=sch_cfg.get("factor", 0.5),
                patience=sch_cfg.get("patience", 20),
                threshold=sch_cfg.get("threshold", 1e-4),
                threshold_mode=sch_cfg.get("threshold_mode", "rel"),
                cooldown=sch_cfg.get("cooldown", 0),
                min_lr=sch_cfg.get("min_lr", 1e-6),
                verbose=False,
            )
            monitor = sch_cfg.get("monitor", "valid/mae")
            return {"optimizer": opt, "lr_scheduler": {"scheduler": scheduler, "monitor": monitor}}
        if name == "cosine":
            from torch.optim.lr_scheduler import CosineAnnealingLR
            tmax = sch_cfg.get("t_max", 100)
            min_lr = sch_cfg.get("min_lr", 1e-6)
            return {"optimizer": opt, "lr_scheduler": CosineAnnealingLR(opt, T_max=tmax, eta_min=min_lr)}
        return opt

    # ----- masking utilities -----
    @staticmethod
    def _build_mask(labels: torch.Tensor, masks: Optional[torch.Tensor]) -> torch.Tensor:
        if masks is not None:
            return masks.bool()
        return torch.isfinite(labels)

    def _masked_loss(self, preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        losses = []
        for t in range(self.n_prop):
            mt = mask[:, t]
            if mt.any():
                losses.append(self.criterion(preds[mt, t], labels[mt, t]))
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=preds.device)

    def _masked_mae(self, preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        vals = []
        for t in range(self.n_prop):
            mt = mask[:, t]
            if mt.any():
                vals.append(self.criterion_mae(preds[mt, t], labels[mt, t]))
        return torch.stack(vals).mean() if vals else torch.tensor(0.0, device=preds.device)

    def _masked_rmse(self, preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        vals = []
        for t in range(self.n_prop):
            mt = mask[:, t]
            if mt.any():
                vals.append(torch.sqrt(self.criterion_mse(preds[mt, t], labels[mt, t])))
        return torch.stack(vals).mean() if vals else torch.tensor(0.0, device=preds.device)

    def _log_metrics(self, metrics: dict, labels: torch.Tensor, prefix: str):
        bs = int(labels.shape[0]) if labels is not None else 64
        self.log_dict(metrics, batch_size=bs)

    def calculate_errors(self, preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, prefix: str = ""):
        loss = self._masked_loss(preds, labels, mask)
        metrics = {
            f"{prefix}/loss": loss,
            f"{prefix}/mae":  self._masked_mae(preds, labels, mask),
            f"{prefix}/rmse": self._masked_rmse(preds, labels, mask),
        }
        for i, prop in enumerate(self.props):
            mt = mask[:, i]
            if mt.any():
                mae_i  = self.criterion_mae(preds[mt, i], labels[mt, i])
                rmse_i = torch.sqrt(self.criterion_mse(preds[mt, i], labels[mt, i]))
                metrics[f"{prefix}/props-mae/{prop}"]  = mae_i
                metrics[f"{prefix}/props-rmse/{prop}"] = rmse_i
        self._log_metrics(metrics, labels, prefix)
        return metrics

    # ----- core -----
    def _encode(self, feats: Data) -> torch.Tensor:
        return self.encoder(
            feats.x,
            feats.edge_index,
            getattr(feats, "edge_attr", None),
            feats.batch,
        )  # [B, D]

    def embed(self, feats: Data, detach: bool = True, to_cpu: bool = True) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            embs = self._encode(feats)
            if detach:
                embs = embs.detach()
            if to_cpu:
                embs = embs.cpu()
        return embs  # [B, D]

    def forward(self, feats: Data) -> torch.Tensor:
        embs = self._encode(feats)
        preds = self.head(embs)
        return preds  # [B, T]

    # ----- steps -----
    def training_step(self, batch, batch_idx):
        feats  = batch.get("feats")
        masks  = batch.get("masks")
        labels = batch.get("labels")
        preds = self.forward(feats)
        mask  = self._build_mask(labels, masks)
        metrics = self.calculate_errors(preds, labels, mask, "train")
        self.log("loss", metrics["train/loss"], prog_bar=False, batch_size=labels.shape[0])
        return metrics["train/loss"]

    def validation_step(self, batch, batch_idx):
        feats  = batch.get("feats")
        masks  = batch.get("masks")
        labels = batch.get("labels")
        with torch.no_grad():
            preds = self.forward(feats)
        mask = self._build_mask(labels, masks)
        return self.calculate_errors(preds, labels, mask, "valid")

    def test_step(self, batch, batch_idx):
        feats  = batch.get("feats")
        masks  = batch.get("masks")
        labels = batch.get("labels")
        with torch.no_grad():
            preds = self.forward(feats)
        mask = self._build_mask(labels, masks)
        return self.calculate_errors(preds, labels, mask, "test")

    # ----- predict -----
    def set_emit_embeddings(self, flag: bool = True):
        self.emit_embeddings = bool(flag)

    def predict_step(self, batch, batch_idx):
        smiles = batch.get("smiles")
        feats  = batch.get("feats")
        types  = batch.get("types")
        with torch.no_grad():
            preds = self.forward(feats)
            out = {"smiles": smiles, "types": types, "preds": preds}
            if self.emit_embeddings:
                out["embeddings"] = self.embed(feats, detach=True, to_cpu=True)
        return out
