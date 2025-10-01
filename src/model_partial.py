from __future__ import annotations
from typing import Optional, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch_geometric.nn.models import AttentiveFP


class RegressionHead(nn.Module):  # plain nn.Module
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


class _Adapter(nn.Module):
    """Small residual adapter for task specialisation."""
    def __init__(self, dim: int, bottleneck: int = 64, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, bottleneck),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.net(h)


class AttentiveFPModelPartial(pl.LightningModule):
    """
    Partially shared multi-task AttentiveFP:
      - one shared AttentiveFP encoder -> graph embedding h_G
      - per-task adapter + per-task regression head (1 output each)
    Output: [B, n_prop]
    """

    def __init__(
        self,
        props,
        in_channels: int = 39,
        edge_dim: int = 11,
        hidden_channels: int = 64,
        out_channels: int = 128,
        num_layers: int = 2,
        num_timesteps: int = 2,
        dropout: float = 0.1,
        adapter_bottleneck: int = 64,
        adapter_dropout: float = 0.0,
    ):
        super().__init__()
        self.props = list(props)
        self.n_prop = len(self.props)

        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_timesteps = num_timesteps
        self.dropout = dropout
        self.adapter_bottleneck = adapter_bottleneck
        self.adapter_dropout = adapter_dropout

        # Optimiser/scheduler config (to be set by training script)
        self.optim: Optional[Dict] = None

        self.encoder = AttentiveFP(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            edge_dim=edge_dim,
            num_layers=num_layers,
            num_timesteps=num_timesteps,
            dropout=dropout,
        )

        self.adapters = nn.ModuleList([
            _Adapter(out_channels, bottleneck=adapter_bottleneck, dropout=adapter_dropout)
            for _ in range(self.n_prop)
        ])
        self.heads = nn.ModuleList([
            RegressionHead(n_prop=1, dim=out_channels)
            for _ in range(self.n_prop)
        ])

        self.criterion = nn.HuberLoss(delta=1.0, reduction="mean")
        self.criterion_mae = nn.L1Loss(reduction="mean")
        self.criterion_mse = nn.MSELoss(reduction="mean")

        self.emit_embeddings = False

    # ---- config-driven optimisers ----
    def configure_optimizers(self):
        cfg = self.optim or {}
        algo = (cfg.get("name") or cfg.get("algorithm") or "adamw").lower()
        lr = float(cfg.get("lr", 3e-4))
        wd = float(cfg.get("weight_decay", 1e-4))
        betas = tuple(cfg.get("betas", (0.9, 0.999)))
        eps = float(cfg.get("eps", 1e-8))

        if algo == "adam":
            opt = torch.optim.Adam(self.parameters(), lr=lr, betas=betas, eps=eps)
        else:
            opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd, betas=betas, eps=eps)

        sch_cfg = cfg.get("scheduler")
        if not sch_cfg:
            return opt

        name = (sch_cfg.get("name") or "cosine").lower()
        if name == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=sch_cfg.get("t_max", 100), eta_min=sch_cfg.get("min_lr", 1e-6)
            )
            return {"optimizer": opt, "lr_scheduler": sched}
        if name == "plateau":
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode=sch_cfg.get("mode", "min"),
                factor=sch_cfg.get("factor", 0.5),
                patience=sch_cfg.get("patience", 10),
                min_lr=sch_cfg.get("min_lr", 1e-6),
            )
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "monitor": "valid/mae"}}
        return opt

    # --------- mask/metrics ----------
    @staticmethod
    def _build_mask(labels: torch.Tensor, masks: torch.Tensor | None):
        if masks is not None:
            return masks.bool()
        return torch.isfinite(labels)

    def _masked_loss(self, preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor):
        losses = []
        for t in range(self.n_prop):
            mt = mask[:, t]
            if mt.any():
                losses.append(self.criterion(preds[mt, t], labels[mt, t]))
        return torch.stack(losses).mean() if len(losses) else torch.tensor(0.0, device=preds.device)

    def _masked_mae(self, preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor):
        vals = []
        for t in range(self.n_prop):
            mt = mask[:, t]
            if mt.any():
                vals.append(self.criterion_mae(preds[mt, t], labels[mt, t]))
        return torch.stack(vals).mean() if vals else torch.tensor(0.0, device=preds.device)

    def _masked_rmse(self, preds: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor):
        vals = []
        for t in range(self.n_prop):
            mt = mask[:, t]
            if mt.any():
                vals.append(torch.sqrt(self.criterion_mse(preds[mt, t], labels[mt, t])))
        return torch.stack(vals).mean() if vals else torch.tensor(0.0, device=preds.device)

    def _log_metrics(self, preds, labels, mask, prefix, batch_size=64):
        metrics = {
            f"{prefix}/loss": self._masked_loss(preds, labels, mask),
            f"{prefix}/mae": self._masked_mae(preds, labels, mask),
            f"{prefix}/rmse": self._masked_rmse(preds, labels, mask),
        }
        for i, prop in enumerate(self.props):
            mt = mask[:, i]
            if mt.any():
                mae_i = self.criterion_mae(preds[mt, i], labels[mt, i])
                rmse_i = torch.sqrt(self.criterion_mse(preds[mt, i], labels[mt, i]))
                metrics[f"{prefix}/props-mae/{prop}"] = mae_i
                metrics[f"{prefix}/props-rmse/{prop}"] = rmse_i
        self.log_dict(metrics, batch_size=batch_size)
        return metrics

    # --------- steps ----------
    def training_step(self, batch, batch_idx):
        feats = batch.get("feats")
        masks = batch.get("masks")
        labels = batch.get("labels")
        preds = self.forward(feats)
        mask = self._build_mask(labels, masks)
        metrics = self._log_metrics(preds, labels, mask, prefix="train", batch_size=getattr(feats, "num_graphs", 64))
        metrics["loss"] = metrics["train/loss"]
        return metrics

    def validation_step(self, batch, batch_idx):
        feats = batch.get("feats")
        masks = batch.get("masks")
        labels = batch.get("labels")
        with torch.no_grad():
            preds = self.forward(feats)
        mask = self._build_mask(labels, masks)
        return self._log_metrics(preds, labels, mask, prefix="valid", batch_size=getattr(feats, "num_graphs", 64))

    def test_step(self, batch, batch_idx):
        feats = batch.get("feats")
        masks = batch.get("masks")
        labels = batch.get("labels")
        with torch.no_grad():
            preds = self.forward(feats)
        mask = self._build_mask(labels, masks)
        return self._log_metrics(preds, labels, mask, prefix="test", batch_size=getattr(feats, "num_graphs", 64))

    # --------- core ----------
    def forward(self, feats):
        hG = self.encoder(feats.x, feats.edge_index, feats.edge_attr, feats.batch)  # [B, D]
        outs = []
        for adapter, head in zip(self.adapters, self.heads):
            hi = adapter(hG)
            yi = head(hi)  # [B, 1]
            outs.append(yi)
        return torch.cat(outs, dim=1)  # [B, n_prop]

    # --------- predict ----------
    def set_emit_embeddings(self, flag: bool):
        self.emit_embeddings = bool(flag)

    def predict_step(self, batch, batch_idx):
        smiles = batch.get("smiles")
        feats = batch.get("feats")
        types = batch.get("types")
        with torch.no_grad():
            hG = self.encoder(feats.x, feats.edge_index, feats.edge_attr, feats.batch)
            outs = []
            for adapter, head in zip(self.adapters, self.heads):
                hi = adapter(hG)
                yi = head(hi)
                outs.append(yi)
            preds = torch.cat(outs, dim=1)
            out = {"smiles": smiles, "types": types, "preds": preds}
            if self.emit_embeddings:
                out["embeddings"] = hG.detach().cpu()  # ensure CPU for downstream
            return out
