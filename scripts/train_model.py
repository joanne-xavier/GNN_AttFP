#----Adapted Training Script -----#
# Original Code from SurfPro Directory: https://github.com/BigChemistry-RobotLab/SurfPro/

import os, sys
from pathlib import Path
import pickle
import inspect

# --- project root ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint, Callback

from src.config import load_cfg

torch.use_deterministic_algorithms(True)
#Epoch printer
class EpochPrinter(Callback):
    def __init__(self, show_props=2):
        super().__init__()
        self.show_props = show_props

    def _current_lr(self, trainer):
        if not trainer.optimizers:
            return float("nan")
        try:
            return trainer.optimizers[0].param_groups[0]["lr"]
        except Exception:
            return float("nan")

    def on_validation_epoch_end(self, trainer, pl_module):
        epoch_idx = trainer.current_epoch + 1
        lr = self._current_lr(trainer)
        metrics = {}
        for k, v in trainer.callback_metrics.items():
            if isinstance(v, torch.Tensor):
                try:
                    v = v.detach().float().item()
                except Exception:
                    pass
            metrics[k] = v
        parts = [f"Epoch {epoch_idx:03d}", f"LR {lr:.3e}"]
        if "valid/mae" in metrics and metrics["valid/mae"] == metrics["valid/mae"]:
            parts.append(f"valid/mae {metrics['valid/mae']:.5f}")
        props = getattr(pl_module, "props", [])
        for prop in props[: self.show_props]:
            for m in ("mae", "rmse"):
                key = f"valid/props-{m}/{prop}"
                if key in metrics and metrics[key] == metrics[key]:
                    parts.append(f"{prop} {m.upper()} {metrics[key]:.5f}")
        print(" | ".join(parts), flush=True)

# ---------- Helpers ----------
def _sel(cfg, key, default=None):
    v = OmegaConf.select(cfg, key)
    return default if v is None else v

def _load_model_class(cfg):
    import importlib
    cls_path = getattr(cfg.model, "class", None)
    if cls_path:
        mod_path, cls_name = cls_path.split(":")
        return getattr(importlib.import_module(mod_path), cls_name)
    kind = str(getattr(cfg.model, "kind", "shared")).lower()
    if kind == "shared":
        from src import model as M
        return getattr(M, "AttentiveFPModel")
    elif kind in ("partial", "partially_shared", "partially-shared"):
        mod = importlib.import_module("src.model_partial")
        return getattr(mod, "AttentiveFPModelPartial")
    elif kind == "separate":
        mod = importlib.import_module("src.model_separate")
        return getattr(mod, "AttentiveFPModelSeparate")
    raise ValueError(f"Unknown model.kind={kind!r} or model.class missing.")

def _extract_optim_cfg(cfg):
    lr = _sel(cfg, "optim.lr", _sel(cfg, "train.optimizer.lr", 3e-4))
    optim_cfg = {
        "lr": float(lr),
        "weight_decay": float(_sel(cfg, "optim.weight_decay", _sel(cfg, "train.optimizer.weight_decay", 1e-4))),
        "betas": tuple(_sel(cfg, "optim.betas", _sel(cfg, "train.optimizer.betas", [0.9, 0.999]))),
        "eps": float(_sel(cfg, "optim.eps", _sel(cfg, "train.optimizer.eps", 1e-8))),
        "algorithm": _sel(cfg, "optim.algorithm", _sel(cfg, "train.optimizer.name", "adamw")),
    }
    sched = _sel(cfg, "scheduler", _sel(cfg, "train.scheduler", None))
    if sched is not None:
        optim_cfg["scheduler"] = OmegaConf.to_container(sched, resolve=True)
    return optim_cfg

def _build_model(cfg, model_cls, propnames, in_channels=None, edge_dim=None):
    hidden = _sel(cfg, "model.hidden_channels") or _sel(cfg, "model.hidden_dim")
    outc   = _sel(cfg, "model.out_channels")   or _sel(cfg, "model.out_dim")
    candidate = dict(
        props=propnames,
        hidden_channels=int(hidden),
        out_channels=int(outc),
        num_layers=int(_sel(cfg, "model.num_layers", 2)),
        num_timesteps=int(_sel(cfg, "model.num_timesteps", 2)),
        dropout=float(_sel(cfg, "model.dropout", 0.0)),
    )
    if in_channels is not None: candidate["in_channels"] = in_channels
    if edge_dim is not None:    candidate["edge_dim"]    = edge_dim

    sig = inspect.signature(model_cls.__init__)
    allowed = {k: v for k, v in candidate.items() if k in sig.parameters}
    model = model_cls(**allowed)

    optim_cfg = _extract_optim_cfg(cfg)
    try:
        if hasattr(model, "save_hyperparameters"):
            model.save_hyperparameters({"optim": optim_cfg})
    except Exception:
        pass
    setattr(model, "optim", optim_cfg)

    export_embeddings = bool(_sel(cfg, "dataloader.export_embeddings.enabled", False))
    if hasattr(model, "set_emit_embeddings"):
        try:
            model.set_emit_embeddings(export_embeddings)
        except Exception:
            pass
    else:
        setattr(model, "emit_embeddings", export_embeddings)

    return model

def _fold_dir(models_root: Path, fold: int) -> Path:
    d = models_root / f"fold{fold}"
    d.mkdir(parents=True, exist_ok=True)
    return d

def _find_resume_ckpt(models_dir: Path) -> str | None:
    last = models_dir / "last.ckpt"
    if last.exists():
        return str(last)
    cks = sorted(models_dir.glob("fold*-epoch*.ckpt")) or sorted(models_dir.glob("epoch*.ckpt"))
    if cks:
        cks.sort(key=lambda p: p.stat().st_mtime)
        return str(cks[-1])
    return None

def _unscale_preds_if_needed(cfg, surfpro, preds: np.ndarray) -> np.ndarray:
    try:
        if bool(getattr(cfg.task, "scale", False) and getattr(surfpro, "scaled", False)):
            try:
                return surfpro.unscale(preds)
            except Exception:
                pass
            if getattr(surfpro, "scaler", None) is not None:
                try:
                    return surfpro.scaler.inverse_transform(preds)
                except Exception:
                    pass
            if all(hasattr(surfpro, k) for k in ("y_mean", "y_std")):
                return preds * np.asarray(surfpro.y_std) + np.asarray(surfpro.y_mean)
    except Exception:
        pass
    return preds

# ---------- Main ----------
def main():
    cfg = load_cfg(PROJECT_ROOT / "params.yaml")
    seed = int(_sel(cfg, "train.seed", _sel(cfg, "model.seed", 42)))
    pl.seed_everything(seed, workers=True)

    workdir     = Path(f"{cfg.host.workdir}/out/{cfg.task.name}").resolve()
    models_root = workdir / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    # unpickle support types
    import __main__
    from src.dataloader import SurfProDB, DataSplit
    __main__.SurfProDB = SurfProDB
    __main__.DataSplit = DataSplit

    with open(f"{cfg.host.workdir}/data/{cfg.task.name}/surfpro.pkl", "rb") as f:
        surfpro = pickle.load(f)

    print("test split:", surfpro.test)
    for i in range(len(surfpro.train)):
        print("train", i, "\t", len(surfpro.train[i].smiles))
        print("valid", i, "\t", len(surfpro.valid[i].smiles))

    in_channels = getattr(surfpro, "in_channels", None)
    edge_dim    = getattr(surfpro, "edge_dim", None)
    print(f"[INFO] Feature dims -> in_channels={in_channels}, edge_dim={edge_dim}, n_prop={len(surfpro.propnames)}")

    # Base test df
    base_test_df = getattr(surfpro, "test_df", None)
    if isinstance(base_test_df, pd.DataFrame):
        test_df = base_test_df.copy().reset_index(drop=True)
    else:
        smiles = getattr(surfpro.test, "smiles", [])
        types  = getattr(surfpro.test, "types", ["NA"] * len(smiles))
        test_df = pd.DataFrame({"SMILES": smiles, "type": types})

    # DataLoaders (CPU-friendly defaults)
    test_loader = surfpro.test.loader(shuffle=False, num_workers=0, pin_memory=False)

    model_cls = _load_model_class(cfg)
    max_epochs = int(_sel(cfg, "train.max_epochs", 200))
    grad_clip  = _sel(cfg, "train.grad_clip", None)

    for fold in range(cfg.task.n_splits):
        print(f"\n========== FOLD {fold} / {cfg.task.n_splits - 1} ==========")
        train_loader = surfpro.train[fold].loader(shuffle=True,  num_workers=0, pin_memory=False)
        valid_loader = surfpro.valid[fold].loader(shuffle=False, num_workers=0, pin_memory=False)

        fold_dir = _fold_dir(models_root, fold)
        ckpt_cb = ModelCheckpoint(
            dirpath=str(fold_dir),
            filename=f"fold{fold}-epoch{{epoch:03d}}",
            monitor="valid/mae", mode="min",
            save_top_k=1, save_last=True, auto_insert_metric_name=False,
        )
        callbacks = [
            EarlyStopping(monitor="valid/mae", patience=int(_sel(cfg, "train.early_stopping.patience", 30)), mode="min", check_on_train_epoch_end=False),
            LearningRateMonitor(logging_interval="epoch"),
            EpochPrinter(show_props=min(2, len(surfpro.propnames))),
            ckpt_cb,
        ]

        model = _build_model(cfg, model_cls, surfpro.propnames, in_channels=in_channels, edge_dim=edge_dim)
        print(f"Built model: {model.__class__.__name__}")

        trainer = pl.Trainer(
            max_epochs=max_epochs,
            accelerator="cpu",
            devices=1,
            precision=32,
            default_root_dir=str(fold_dir),
            callbacks=callbacks,
            log_every_n_steps=10,
            enable_checkpointing=True,
            gradient_clip_val=grad_clip,
        )

        resume_ckpt = _find_resume_ckpt(fold_dir)
        if resume_ckpt:
            print(f"[INFO] Resuming FOLD {fold} from: {resume_ckpt}")

        # ---- Train ----
        trainer.fit(model, train_loader, valid_loader, ckpt_path=resume_ckpt)

        # ---- Export BEST checkpoint → flat .pt and reload into model for prediction ----
        best_ckpt_path = ckpt_cb.best_model_path
        print(f"[INFO] Best checkpoint for fold {fold}: {best_ckpt_path}")

        best_state = None
        if best_ckpt_path and Path(best_ckpt_path).exists():
            ckpt = torch.load(best_ckpt_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt)
            # Clean common prefixes if present (safe no-ops otherwise)
            best_state = {k.replace("model.", "").replace("net.", ""): v for k, v in state.items()}
        else:
            print("[WARN] No best checkpoint found; falling back to current model state_dict().")
            best_state = model.state_dict()

        # Save BEST weights to both locations
        torch.save(best_state, fold_dir / f"model{fold}.pt")
        torch.save(best_state, models_root / f"model{fold}.pt")
        print(f"[DONE] Exported BEST weights to: {fold_dir / f'model{fold}.pt'} and {models_root / f'model{fold}.pt'}")

        # Reload BEST into the in-memory model before prediction
        try:
            model.load_state_dict(best_state, strict=True)
        except Exception as e:
            print(f"[WARN] Strict load failed with BEST weights, retrying non-strict: {e}")
            model.load_state_dict(best_state, strict=False)

        # ---- Predict TEST with BEST weights ----
        preds_batches = trainer.predict(model, test_loader)
        preds = torch.cat([b.get("preds") for b in preds_batches]).detach().cpu().float().numpy()

        preds_real = _unscale_preds_if_needed(cfg, surfpro, preds)
        for i, prop in enumerate(surfpro.propnames):
            test_df[f"{prop}_fold{fold}"] = preds_real[:, i]

    out_csv = workdir / "test_preds_folds.csv"
    test_df.reset_index(drop=True).to_csv(out_csv, index=False)
    print(f"[INFO] Wrote {out_csv}")

if __name__ == "__main__":
    main()
