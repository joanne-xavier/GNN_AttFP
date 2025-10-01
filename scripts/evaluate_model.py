#----Adapted Evaluate Script -----#
# Original Code from SurfPro Directory: https://github.com/BigChemistry-RobotLab/SurfPro/

from __future__ import annotations

import importlib
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import inspect
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

try:
    import torch
    import pytorch_lightning as pl
except Exception:
    torch = None
    pl = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_cfg
from src.dataloader import SurfProDB, DataSplit  # noqa: F401


###########--------------- helpers ----------------################
def _sel(cfg, key: str, default=None):
    try:
        v = OmegaConf.select(cfg, key)
    except TypeError:
        v = OmegaConf.select(cfg, key, default=None)
    return default if v is None else v

def _arch_paths(cfg) -> dict:
    """Paths now scoped only by task (no <kind>/ subfolder)."""
    kind = str(getattr(cfg.model, "kind", "shared")).lower()
    root = Path(f"{cfg.host.workdir}/out/{cfg.task.name}").resolve()
    return {
        "kind": kind,
        "root": root,
        "models_root": root / "models",
        "plots_dir": root / "plots" / "parity",
        "preds_folds": root / "test_preds_folds.csv",
        "df_ensemble_preds": root / "df_ensemble_preds.csv",
        "metrics_json": root / "results_test_metrics.json",
    }

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _mask_xy(y_true, y_pred) -> Tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    m = np.isfinite(yt) & np.isfinite(yp)
    return yt[m], yp[m]

def calc_metrics(y_true, y_pred) -> Tuple[float, float, float]:
    yt, yp = _mask_xy(y_true, y_pred)
    if yt.size == 0:
        return np.nan, np.nan, np.nan
    mae = mean_absolute_error(yt, yp)
    rmse = root_mean_squared_error(yt, yp)
    r2 = r2_score(yt, yp) if yt.size > 1 else np.nan
    return float(mae), float(rmse), float(r2)

def _parity_plot(y_true, y_pred, outpath: Path, title: str):
    yt, yp = _mask_xy(y_true, y_pred)
    mae, rmse, r2 = calc_metrics(yt, yp)
    plt.figure()
    if yt.size:
        plt.scatter(yt, yp, alpha=0.6)
        lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
        plt.plot([lo, hi], [lo, hi], "r--")
    else:
        plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("True")
    plt.ylabel("Predicted")
    r2_txt = "nan" if np.isnan(r2) else f"{r2:.3f}"
    plt.title(f"{title}\nMAE={mae:.3f}  RMSE={rmse:.3f}  R²={r2_txt}")
    _ensure_dir(outpath.parent)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


# #####--------------- scaling -----------########
class PerPropScaler:
    def __init__(self, surfpro):
        self.props = list(getattr(surfpro, "propnames", []))
        self.P = len(self.props)
        self.scaler = getattr(surfpro, "scaler", None)

        self.center = None
        self.scale = None
        if self.scaler is not None:
            for cname in ["center_", "location_", "median_", "center", "median"]:
                if hasattr(self.scaler, cname):
                    self.center = np.asarray(getattr(self.scaler, cname), dtype=float); break
            for sname in ["scale_", "scale"]:
                if hasattr(self.scaler, sname):
                    self.scale = np.asarray(getattr(self.scaler, sname), dtype=float); break

        if self.center is None:
            for cname in ["y_center", "y_median", "y_mean"]:
                if hasattr(surfpro, cname):
                    self.center = np.asarray(getattr(surfpro, cname), dtype=float); break
        if self.scale is None:
            for sname in ["y_scale", "y_iqr", "y_std"]:
                if hasattr(surfpro, sname):
                    self.scale = np.asarray(getattr(surfpro, sname), dtype=float); break

        if self.center is None: self.center = np.zeros(self.P, dtype=float)
        if self.scale  is None: self.scale  = np.ones(self.P, dtype=float)
        self.scale = np.where(self.scale == 0.0, 1.0, self.scale)

    def to_scaled_prop(self, i: int, vec) -> np.ndarray:
        a = np.asarray(vec, dtype=float).reshape(-1)
        return (a - float(self.center[i])) / float(self.scale[i])
    def to_real_prop(self, i: int, vec) -> np.ndarray:
        a = np.asarray(vec, dtype=float).reshape(-1)
        return a * float(self.scale[i]) + float(self.center[i])
    def to_scaled_matrix(self, mat) -> np.ndarray:
        A = np.asarray(mat, dtype=float)
        return (A - self.center.reshape(1, -1)) / self.scale.reshape(1, -1)
    def to_real_matrix(self, mat) -> np.ndarray:
        A = np.asarray(mat, dtype=float)
        return A * self.scale.reshape(1, -1) + self.center.reshape(1, -1)

def _has_scaling(cfg, surfpro) -> bool:
    return bool(getattr(cfg.task, "scale", False) or getattr(surfpro, "scaled", False))


# ------------------------ autorun predict (optional) ------------------------
def _load_model_class(cfg):
    cls_path = getattr(cfg.model, "class", None)
    if cls_path:
        mod, name = cls_path.split(":")
        return getattr(importlib.import_module(mod), name)
    kind = str(getattr(cfg.model, "kind", "shared")).lower()
    if kind == "shared":
        from src.model import AttentiveFPModel; return AttentiveFPModel
    if kind in ("partial", "partially_shared", "partially-shared"):
        mod = importlib.import_module("src.model_partial"); return getattr(mod, "AttentiveFPModelPartial")
    if kind == "separate":
        mod = importlib.import_module("src.model_separate"); return getattr(mod, "AttentiveFPModelSeparate")
    raise ValueError(f"Unknown cfg.model.kind={kind!r}")

def _build_model(cfg, surfpro):
    Model = _load_model_class(cfg)
    def pick(*keys, default=None):
        for k in keys:
            v = _sel(cfg, k, None)
            if v is not None: return v
        return default
    kwargs = dict(
        props=list(getattr(surfpro, "propnames", [])),
        hidden_channels=int(pick("model.hidden_channels","model.hidden_dim", default=64)),
        out_channels=int(pick("model.out_channels","model.out_dim", default=128)),
        num_layers=int(pick("model.num_layers", default=2)),
        num_timesteps=int(pick("model.num_timesteps", default=2)),
        dropout=float(pick("model.dropout", default=0.1)),
        in_channels=int(getattr(surfpro, "in_channels", 39)),
        edge_dim=int(getattr(surfpro, "edge_dim", 11)),
        adapter_bottleneck=pick("model.adapter_bottleneck"),
        adapter_dropout=pick("model.adapter_dropout"),
    )
    # filter None by signature
    sig = inspect.signature(Model.__init__)
    kwargs = {k: v for k, v in kwargs.items() if (v is not None and k in sig.parameters)}
    return Model(**kwargs).eval()

def _normalize_state_blob(blob: Any) -> Dict[str, Any]:
    if isinstance(blob, dict) and "state_dict" in blob and isinstance(blob["state_dict"], dict):
        return blob["state_dict"]
    if isinstance(blob, dict):
        for k in ("model", "net", "module"):
            if k in blob and isinstance(blob[k], dict):
                return blob[k]
    if isinstance(blob, dict) and all(isinstance(k, str) for k in blob.keys()):
        return blob
    raise TypeError("Unrecognised checkpoint format")

_ADAPTER_LEGACY_PAT = re.compile(r"^adapters\.(\d+)\.(0|1|4)\.(weight|bias)$")
def _remap_partial_adapters(sd: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in sd.items():
        m = _ADAPTER_LEGACY_PAT.match(k)
        if m:
            i, layer, wb = m.groups()
            out[f"adapters.{i}.net.{layer}.{wb}"] = v
        else:
            out[k] = v
    return out

def _load_state_dict_cpu(base_dir: Path, fold: int):
    for name in (f"model{fold}.pt", "model.pt"):
        p = base_dir / name
        if p.exists():
            blob = torch.load(p, map_location="cpu")
            try:
                sd = _normalize_state_blob(blob) if isinstance(blob, dict) else blob
            except Exception:
                sd = blob if isinstance(blob, dict) else {}
            sd = _remap_partial_adapters(sd)
            return sd
    raise FileNotFoundError(f"No model weights found under {base_dir} (tried model{fold}.pt, model.pt)")

def _autorun_predict_if_needed(cfg, surfpro, ap: dict, scaler: Optional[PerPropScaler]) -> None:
    preds_path = ap["preds_folds"]
    if preds_path.exists():
        print("[INFO] Found test_preds_folds.csv — skipping autorun inference.")
        return
    if not bool(_sel(cfg, "inference.autorun", False)):
        print("[INFO] test_preds_folds.csv missing and inference.autorun is False — skipping autorun.")
        return
    if torch is None or pl is None:
        raise RuntimeError("Autorun inference requested but torch/pytorch_lightning not available.")

    print(f"[INFO] Autorun inference to create {preds_path.name} (CPU-only).")
    trainer = pl.Trainer(accelerator="cpu", devices=1, precision=32, max_epochs=1, enable_checkpointing=False, logger=False)

    base_df = getattr(surfpro, "test_df", None)
    if isinstance(base_df, pd.DataFrame) and "SMILES" in base_df.columns:
        df = base_df.loc[:, ["SMILES"] + ([c for c in ["type"] if c in base_df.columns])].copy().reset_index(drop=True)
        if "type" not in df.columns:
            df["type"] = getattr(surfpro.test, "types", ["NA"] * len(df))
    else:
        df = pd.DataFrame({"SMILES": surfpro.test.smiles, "type": surfpro.test.types})

    test_loader = surfpro.test.loader(shuffle=False, num_workers=0, pin_memory=False)
    model = _build_model(cfg, surfpro)
    n_splits = int(_sel(cfg, "task.n_splits", 1))
    models_root = ap["models_root"]

    for fold in range(n_splits):
        state = _load_state_dict_cpu(models_root, fold)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch (autorun). missing={missing[:8]} unexpected={unexpected[:8]}")
        model.eval()
        batches = trainer.predict(model, test_loader)
        preds = np.asarray(torch.cat([b["preds"] for b in batches]).detach().cpu().float())
        if scaler is not None:
            preds = scaler.to_real_matrix(preds)
        for j, prop in enumerate(surfpro.propnames):
            df[f"{prop}_fold{fold}"] = preds[:, j]

    df.to_csv(preds_path, index=False)
    print(f"[INFO] Wrote {preds_path}")


# ------------------------ evaluation core ------------------------
def _calc_all_metrics_for_unit(props: List[str],
                               df_test: pd.DataFrame,
                               n_splits: int,
                               unit: str,
                               scaler: Optional[PerPropScaler],
                               plots_dir: Path,
                               plot_suffix: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for i, prop in enumerate(props):
        out[prop] = {}
        labels = df_test.loc[:, prop].to_numpy(dtype=float)
        fold_preds = []
        pf_metrics = []
        for f in range(n_splits):
            pred_f = df_test.loc[:, f"{prop}_fold{f}"].to_numpy(dtype=float)
            if unit == "scaled" and scaler is not None:
                lab_u = scaler.to_scaled_prop(i, labels)
                pred_u = scaler.to_scaled_prop(i, pred_f)
            else:
                lab_u, pred_u = labels, pred_f
            pf_metrics.append(calc_metrics(lab_u, pred_u))
            fold_preds.append(pred_f)

        pf_metrics = np.asarray(pf_metrics, dtype=float) if pf_metrics else np.empty((0, 3))
        fold_preds = np.stack(fold_preds, axis=0) if fold_preds else np.zeros((1, labels.size))

        out[prop]["avg_mae"]  = float(np.nanmean(pf_metrics[:, 0])) if pf_metrics.size else np.nan
        out[prop]["std_mae"]  = float(np.nanstd(pf_metrics[:, 0]))  if pf_metrics.size else np.nan
        out[prop]["avg_rmse"] = float(np.nanmean(pf_metrics[:, 1])) if pf_metrics.size else np.nan
        out[prop]["std_rmse"] = float(np.nanstd(pf_metrics[:, 1]))  if pf_metrics.size else np.nan
        out[prop]["avg_r2"]   = float(np.nanmean(pf_metrics[:, 2])) if pf_metrics.size else np.nan
        out[prop]["std_r2"]   = float(np.nanstd(pf_metrics[:, 2]))  if pf_metrics.size else np.nan

        ens_raw = np.nanmean(fold_preds, axis=0)
        if unit == "scaled" and scaler is not None:
            lab_u_ens = scaler.to_scaled_prop(i, labels)
            ens_u = scaler.to_scaled_prop(i, ens_raw)
        else:
            lab_u_ens, ens_u = labels, ens_raw

        mae, rmse, r2 = calc_metrics(lab_u_ens, ens_u)
        out[prop]["ensemble_mae"]  = float(mae)
        out[prop]["ensemble_rmse"] = float(rmse)
        out[prop]["ensemble_r2"]   = float(r2)
        out[prop]["ensemble_std_avg"] = float(np.nanmean(np.nanstd(fold_preds, axis=0)))

        _parity_plot(lab_u_ens, ens_u, plots_dir / f"parity_{prop}_ensemble_{plot_suffix}.png",
                     f"{prop} — Ensemble ({unit})")
    return out

def main():
    cfg = load_cfg(PROJECT_ROOT / "params.yaml")
    ap = _arch_paths(cfg)
    _ensure_dir(ap["plots_dir"])

    # load dataset bundle
    dataroot = Path(cfg.host.workdir) / "data" / str(cfg.task.name)
    with open(dataroot / "surfpro.pkl", "rb") as f:
        surfpro = pickle.load(f)
    props = list(getattr(surfpro, "propnames", []))
    n_splits = int(_sel(cfg, "task.n_splits", 1))

    scaler = PerPropScaler(surfpro) if _has_scaling(cfg, surfpro) else None

    # autorun predict to create task-scoped test_preds_folds.csv if missing
    _autorun_predict_if_needed(cfg, surfpro, ap, scaler)

    preds_path = ap["preds_folds"]
    if not preds_path.exists():
        raise FileNotFoundError(f"Missing {preds_path}. Train/predict first or set inference.autorun: true.")
    df_test = pd.read_csv(preds_path)

    # ensure labels present
    for p in props:
        if p not in df_test.columns:
            if hasattr(surfpro, "test_df") and isinstance(surfpro.test_df, pd.DataFrame) and p in surfpro.test_df.columns:
                df_test[p] = surfpro.test_df[p].values
            else:
                df_test[p] = np.nan
        for f in range(n_splits):
            col = f"{p}_fold{f}"
            if col not in df_test.columns:
                raise FileNotFoundError(f"Column missing in test_preds_folds.csv: {col}")

    spaces = [s.lower() for s in (_sel(cfg, "eval.report_spaces", ["real"]) or ["real"])]
    want_scaled = "scaled" in spaces
    want_real   = "real"   in spaces or not want_scaled

    results: Dict[str, Any] = {
        "data":  OmegaConf.to_container(cfg.task,  resolve=True),
        "model": OmegaConf.to_container(cfg.model, resolve=True),
        "kind":  ap["kind"],  # informational only
    }

    if want_scaled:
        results["scaled"] = _calc_all_metrics_for_unit(props, df_test, n_splits, "scaled", scaler, ap["plots_dir"], "scaled")
    if want_real:
        results["real"]   = _calc_all_metrics_for_unit(props, df_test, n_splits, "real",   scaler, ap["plots_dir"], "real")

    _ensure_dir(ap["root"])
    with open(ap["metrics_json"], "w") as f:
        json.dump(results, f, indent=4)
    print(f"[OK] Wrote {ap['metrics_json']}")
    print(f"[OK] Parity plots in {ap['plots_dir']}")

    #######------- “fill-the-table” evaluation------- ########
    df_raw_path   = dataroot / "df_raw.csv"
    df_preds_path = ap["df_ensemble_preds"]
    if df_raw_path.exists() and df_preds_path.exists():
        df_raw   = pd.read_csv(df_raw_path)
        df_preds = pd.read_csv(df_preds_path)
        if "split" not in df_raw.columns:
            test_smiles = set(getattr(surfpro, "smiles", [])) or set(getattr(surfpro.test, "smiles", []))
            df_raw["split"] = np.where(df_raw["SMILES"].isin(test_smiles), "test", "tr_va")

        def _fill_eval(unit: str, suffix: str):
            metrics_all: Dict[str, Dict[str, float]] = {}
            for split in ["tr_va", "test"]:
                truth_split = df_raw.loc[df_raw["split"] == split, ["SMILES", "split"] + props]
                preds_split = df_preds.loc[df_preds["split"] == split, ["SMILES", "split"] + props]
                merged = truth_split.merge(preds_split, on=["SMILES", "split"], suffixes=("_true", "_pred"))
                if merged.empty:
                    metrics_all[split] = {}
                    continue

                y_true = merged[[f"{p}_true" for p in props]].to_numpy(dtype=float)
                y_pred = merged[[f"{p}_pred" for p in props]].to_numpy(dtype=float)

                if unit == "scaled" and scaler is not None:
                    y_true = scaler.to_scaled_matrix(y_true)
                    y_pred = scaler.to_scaled_matrix(y_pred)

                yt, yp = _mask_xy(y_true, y_pred)
                summary = {
                    "mae":  float(mean_absolute_error(yt, yp)) if yt.size else np.nan,
                    "rmse": float(root_mean_squared_error(yt, yp)) if yt.size else np.nan,
                }
                if len(props) > 1:
                    for j, p in enumerate(props):
                        yt_p, yp_p = _mask_xy(y_true[:, j], y_pred[:, j])
                        summary[f"mae_{p}"]  = float(mean_absolute_error(yt_p, yp_p)) if yt_p.size else np.nan
                        summary[f"rmse_{p}"] = float(root_mean_squared_error(yt_p, yp_p)) if yt_p.size else np.nan

                metrics_all[split] = summary

            with open(ap["root"] / f"eval_metrics_{suffix}.json", "w") as f:
                json.dump(metrics_all, f, indent=4, sort_keys=True)
            cols = {}
            for split, md in metrics_all.items():
                cols[f"{split}_mae"]  = {k.replace("mae_", ""): (None if (isinstance(v, float) and np.isnan(v)) else round(v, 4))
                                         for k, v in md.items() if k.startswith("mae")}
                cols[f"{split}_rmse"] = {k.replace("rmse_", ""): (None if (isinstance(v, float) and np.isnan(v)) else round(v, 4))
                                         for k, v in md.items() if k.startswith("rmse")}
            pd.DataFrame(cols).to_csv(ap["root"] / f"eval_metrics_{suffix}.csv")
            print(f"[OK] Wrote {ap['root'] / f'eval_metrics_{suffix}.json'} and {ap['root'] / f'eval_metrics_{suffix}.csv'}")
            return suffix

        if want_scaled: _fill_eval("scaled", "scaled")
        if want_real:   _fill_eval("real",   "real")
    else:
        print("[WARN] Skipping fill-the-table evaluation: missing df_raw.csv or df_ensemble_preds.csv.")

if __name__ == "__main__":
    main()
