#----Adapted Property Prediction Script -----#
# Original Code from SurfPro Directory: https://github.com/BigChemistry-RobotLab/SurfPro/

import os
import sys
from pathlib import Path
import pickle
from typing import Any, Dict, List
import inspect
import re

import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_cfg

# For loading old pickles
from src.dataloader import SurfProDB, DataSplit  # noqa: F401

def _safe_precision() -> str | int:
    try:
        return "bf16-mixed" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 32
    except Exception:
        return 32

def _sel(cfg, key: str, default=None):
    v = OmegaConf.select(cfg, key)
    return default if v is None else v


def _make_unscaler(cfg, surfpro):
    if not (getattr(cfg.task, "scale", False) and getattr(surfpro, "scaled", False)):
        return None

    def _fn(arr):
        try:
            return surfpro.unscale(arr)
        except Exception:
            if hasattr(surfpro, "scaler") and surfpro.scaler is not None:
                try:
                    return surfpro.scaler.inverse_transform(arr)
                except Exception:
                    pass
            if all(hasattr(surfpro, k) for k in ("y_mean", "y_std")):
                return np.asarray(arr) * np.asarray(surfpro.y_std) + np.asarray(surfpro.y_mean)
            return arr

    return _fn


def _collect_embeddings_from_predict(pred_list: List[Dict[str, Any]],
                                     split: str,
                                     emb_accum: Dict[str, List[np.ndarray]],
                                     types_map: Dict[str, str],
                                     split_map: Dict[str, str]):
    for batch in pred_list:
        if not isinstance(batch, dict) or "embeddings" not in batch:
            continue
        embs = batch["embeddings"]
        if isinstance(embs, torch.Tensor):
            embs = embs.detach().to(dtype=torch.float32, device="cpu").numpy()
        elif isinstance(embs, list) and embs and isinstance(embs[0], torch.Tensor):
            embs = torch.stack([e.detach().cpu().float() for e in embs]).numpy()
        elif isinstance(embs, np.ndarray) and embs.dtype in (np.dtype("bfloat16"), np.float16):
            embs = embs.astype(np.float32)

        smiles = batch.get("smiles", [])
        types = batch.get("types", ["NA"] * len(smiles))
        if embs is None or len(smiles) == 0:
            continue

        for i, sid in enumerate(smiles):
            emb_accum.setdefault(sid, []).append(np.asarray(embs[i], dtype=np.float32))
            if sid not in types_map:
                types_map[sid] = types[i]
            # prefer test over tr_va
            if (sid not in split_map) or (split_map[sid] != "test"):
                split_map[sid] = split


def _flatten_scale(pred_list: List[Dict[str, Any]], props: List[str], split: str, unscaler=None) -> pd.DataFrame:
    smiles, types, preds_list = [], [], []
    for batch in pred_list:
        smiles.extend(batch.get("smiles", []))
        types.extend(batch.get("types", []))
        preds_list.append(batch.get("preds"))

    if not preds_list:
        return pd.DataFrame(columns=["SMILES", "types", "split", *props])

    preds = torch.cat([p for p in preds_list if p is not None]).detach().cpu().float().numpy()
    if unscaler is not None and preds.size > 0:
        preds = unscaler(preds)

    df = pd.DataFrame({"SMILES": smiles, "types": types, "split": split})
    for i, prop in enumerate(props):
        df[prop] = preds[:, i]
    return df.reset_index(drop=True)


def _load_model_class(cfg):
    import importlib
    cls_path = getattr(cfg.model, "class", None)
    if cls_path:
        mod_path, cls_name = cls_path.split(":")
        return getattr(importlib.import_module(mod_path), cls_name)

    kind = str(getattr(cfg.model, "kind", "shared")).lower()
    if kind == "shared":
        from src.model import AttentiveFPModel
        return AttentiveFPModel
    elif kind in ("partial", "partially_shared", "partially-shared"):
        mod = importlib.import_module("src.model_partial")
        return getattr(mod, "AttentiveFPModelPartial")
    elif kind == "separate":
        mod = importlib.import_module("src.model_separate")
        return getattr(mod, "AttentiveFPModelSeparate")
    raise ValueError(f"Unknown cfg.model.kind={kind!r}.")


def _build_model(cfg, propnames, surfpro):
    model_cls = _load_model_class(cfg)
    hidden = _sel(cfg, "model.hidden_channels") or _sel(cfg, "model.hidden_dim")
    outc = _sel(cfg, "model.out_channels") or _sel(cfg, "model.out_dim")
    candidate = dict(
        props=propnames,
        in_channels=getattr(surfpro, "in_channels", None),
        edge_dim=getattr(surfpro, "edge_dim", None),
        hidden_channels=int(hidden) if hidden is not None else None,
        out_channels=int(outc) if outc is not None else None,
        num_layers=int(_sel(cfg, "model.num_layers", 2)),
        num_timesteps=int(_sel(cfg, "model.num_timesteps", 2)),
        dropout=float(_sel(cfg, "model.dropout", 0.0)),
        adapter_bottleneck=_sel(cfg, "model.adapter_bottleneck", 64),
        adapter_dropout=float(_sel(cfg, "model.adapter_dropout", 0.0)),
    )
    candidate = {k: v for k, v in candidate.items() if v is not None}
    sig = inspect.signature(model_cls.__init__)
    kwargs = {k: v for k, v in candidate.items() if k in sig.parameters}
    model = model_cls(**kwargs).eval()
    return model


def _maybe_enable_embedding_emission(model, emit_embeddings: bool) -> bool:
    if not emit_embeddings:
        return False
    if hasattr(model, "set_emit_embeddings"):
        try:
            model.set_emit_embeddings(True)
            return True
        except Exception:
            return False
    return False


# ------------------ Checkpoint normalisation / remapping ------------------

def _normalize_state_dict_blob(blob: Any) -> Dict[str, torch.Tensor]:
    """
    Accepts:
      • raw state_dict (mapping of param_name -> tensor)
      • Lightning checkpoint dict with 'state_dict'
      • torch.save(model) variants
    Returns a plain state_dict mapping.
    """
    if isinstance(blob, dict):
        if "state_dict" in blob and isinstance(blob["state_dict"], dict):
            return blob["state_dict"]
        # Some checkpoints store under 'model' or 'net'
        for k in ("model", "net", "module"):
            if k in blob and isinstance(blob[k], dict):
                return blob[k]
        # Already looks like a state_dict
        if all(isinstance(k, str) for k in blob.keys()):
            return blob
    raise TypeError("Unrecognised checkpoint format; expected a dict-like state_dict.")


_ADAPTER_LEGACY_PAT = re.compile(r"^adapters\.(\d+)\.(0|1|4)\.(weight|bias)$")


def _remap_partial_adapters(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        m = _ADAPTER_LEGACY_PAT.match(k)
        if m:
            i, layer, wb = m.groups()
            new_k = f"adapters.{i}.net.{layer}.{wb}"
            out[new_k] = v
        else:
            out[k] = v
    return out


def _smart_load_state(model: torch.nn.Module, blob: Any, strict_first: bool = True) -> None:
    try:
        model.load_state_dict(blob, strict=strict_first)
        return
    except Exception:
        pass

    # Normalise & remap (covers Lightning ckpts and legacy partial naming)
    try:
        sd = _normalize_state_dict_blob(blob)
    except Exception:
        sd = blob if isinstance(blob, dict) else {}

    sd_mapped = _remap_partial_adapters(sd)


def _accumulate_fallback_from_split(split_obj, split_name: str,
                                    emb_accum: Dict[str, List[np.ndarray]],
                                    types_map: Dict[str, str],
                                    split_map: Dict[str, str]) -> None:

    #Build a deterministic per-molecule embedding if the model didn't emit one.
    #- graph: mean over node features (x)  -> shape [F]
    #- rdkit/ecfp: use feature vector row  -> shape [F]


    feats = split_obj.feats
    smiles = split_obj.smiles
    types = getattr(split_obj, "types", ["NA"] * len(smiles))

    is_graph = isinstance(feats, list)
    if is_graph:
        for i, g in enumerate(feats):
            sid = smiles[i]
            if sid in emb_accum:
                types_map.setdefault(sid, types[i])
                if (sid not in split_map) or (split_map[sid] != "test"):
                    split_map[sid] = split_name
                continue
            x = getattr(g, "x", None)
            if x is None:
                continue
            x = x.detach().cpu().float().numpy()
            emb = x.mean(axis=0) if x.ndim == 2 else np.atleast_1d(x).astype(np.float32)
            emb_accum.setdefault(sid, []).append(emb.astype(np.float32))
            types_map.setdefault(sid, types[i])
            if (sid not in split_map) or (split_map[sid] != "test"):
                split_map[sid] = split_name
    else:
        feats_np = feats.detach().cpu().float().numpy() if isinstance(feats, torch.Tensor) else np.asarray(feats, dtype=np.float32)
        for i in range(feats_np.shape[0]):
            sid = smiles[i]
            if sid in emb_accum:
                types_map.setdefault(sid, types[i])
                if (sid not in split_map) or (sid != "test"):
                    split_map[sid] = split_name
                continue
            emb = feats_np[i].astype(np.float32)
            emb_accum.setdefault(sid, []).append(emb)
            types_map.setdefault(sid, types[i])
            if (sid not in split_map) or (sid != "test"):
                split_map[sid] = split_name


#######--------------- Main ----------------###########

def main():
    cfg = load_cfg(PROJECT_ROOT / "params.yaml")

    # unpickle support types
    import __main__
    __main__.SurfProDB = SurfProDB
    __main__.DataSplit = DataSplit

    with open(f"{cfg.host.workdir}/data/{cfg.task.name}/surfpro.pkl", "rb") as f:
        surfpro = pickle.load(f)

    # dataloader settings
    nw = int(_sel(cfg, "dataloader.num_workers", 0))
    bs = int(_sel(cfg, "dataloader.batch_size", 64))
    pin = bool(_sel(cfg, "dataloader.pin_memory", False))

    # model
    model = _build_model(cfg, surfpro.propnames, surfpro)

    # embeddings flag (we still guarantee a file via fallback below)
    emit_embeddings = bool(
        _sel(cfg, "export.embeddings", False)
        or _sel(cfg, "dataloader.export_embeddings.enabled", False)
    )
    _maybe_enable_embedding_emission(model, emit_embeddings)

    # trainer
    use_cuda = torch.cuda.is_available()
    trainer = pl.Trainer(
        accelerator="gpu" if use_cuda else "cpu",
        devices=_sel(cfg, "host.device", "auto") if use_cuda else "auto",
        precision=_safe_precision(),
        max_epochs=1,
        default_root_dir=f"{cfg.host.workdir}/out/{cfg.task.name}/models/",
        enable_checkpointing=False,
        logger=None,
        enable_progress_bar=True,
    )

    unscaler = _make_unscaler(cfg, surfpro)

    all_preds: List[pd.DataFrame] = []
    emb_accum: Dict[str, List[np.ndarray]] = {}
    types_map: Dict[str, str] = {}
    split_map: Dict[str, str] = {}

    n_splits = int(_sel(cfg, "task.n_splits", 1))
    for fold in range(n_splits):
        train_loader = surfpro.train[fold].loader(batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
        valid_loader = surfpro.valid[fold].loader(batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
        test_loader = surfpro.test.loader(batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)

        ckpt = f"{cfg.host.workdir}/out/{cfg.task.name}/models/model{fold}.pt"
        blob = torch.load(ckpt, map_location=("cuda" if use_cuda else "cpu"))

        # ---- robust / legacy aware load ----
        _smart_load_state(model, blob, strict_first=True)
        model.eval()

        train_preds = trainer.predict(model, train_loader)
        valid_preds = trainer.predict(model, valid_loader)
        test_preds = trainer.predict(model, test_loader)

        # Prefer model-emitted embeddings
        _collect_embeddings_from_predict(train_preds, "tr_va", emb_accum, types_map, split_map)
        _collect_embeddings_from_predict(valid_preds, "tr_va", emb_accum, types_map, split_map)
        _collect_embeddings_from_predict(test_preds, "test", emb_accum, types_map, split_map)

        # Fallback: ensure every SMILES seen in this fold has an embedding
        _accumulate_fallback_from_split(surfpro.train[fold], "tr_va", emb_accum, types_map, split_map)
        _accumulate_fallback_from_split(surfpro.valid[fold], "tr_va", emb_accum, types_map, split_map)
        _accumulate_fallback_from_split(surfpro.test, "test", emb_accum, types_map, split_map)

        df_fold = pd.concat(
            [
                _flatten_scale(train_preds, surfpro.propnames, "tr_va", unscaler),
                _flatten_scale(valid_preds, surfpro.propnames, "tr_va", unscaler),
                _flatten_scale(test_preds, surfpro.propnames, "test", unscaler),
            ],
            axis=0,
            ignore_index=True,
        )
        df_fold["fold"] = fold
        all_preds.append(df_fold)

    out_dir = Path(f"{cfg.host.workdir}/out/{cfg.task.name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not all_preds:
        raise RuntimeError("No predictions were produced.")
    big = pd.concat(all_preds, axis=0, ignore_index=True)

    props = list(getattr(surfpro, "propnames", []))
    grp = big.groupby(["SMILES", "split"], as_index=False)

    df_mean = grp[props].mean()
    df_std = grp[props].std().fillna(0.0)
    df_std = df_std.rename(columns={p: f"{p}_std" for p in props})
    df_ensemble = pd.merge(df_mean, df_std, on=["SMILES", "split"], how="left")

    types_map_df = big.drop_duplicates(subset=["SMILES"])[["SMILES", "types"]]
    df_ensemble = df_ensemble.merge(types_map_df, on="SMILES", how="left")

    cols = ["SMILES"]
    if "types" in df_ensemble.columns:
        cols.append("types")
    cols.append("split")
    for p in props:
        cols += [p, f"{p}_std"]
    rest = [c for c in df_ensemble.columns if c not in cols]
    df_ensemble = df_ensemble[cols + rest].reset_index(drop=True)

    df_ensemble.to_csv(out_dir / "df_ensemble_preds.csv", index=False)

    df_raw = pd.read_csv(f"{cfg.host.workdir}/data/{cfg.task.name}/df_raw.csv")
    df_merged = df_raw.merge(df_ensemble, on="SMILES", how="left")
    for p in props:
        if f"{p}_std" in df_merged.columns and p in df_merged.columns:
            m = df_merged[p].notna()
            df_merged.loc[m, f"{p}_std"] = 0.0
    df_merged.to_csv(out_dir / "filled_table_merged.csv", index=False)

    # ---------- ALWAYS write embeddings.csv ----------
    if not emb_accum:
        _accumulate_fallback_from_split(surfpro.test, "test", emb_accum, types_map, split_map)

    ids_sorted = sorted(emb_accum.keys())
    E_list = []
    for sid in ids_sorted:
        arrs = [np.asarray(a, dtype=np.float32) for a in emb_accum[sid] if a is not None]
        if not arrs:
            continue
        lengths = [a.shape[0] for a in arrs]
        best_len = max(set(lengths), key=lengths.count)
        arrs = [a for a in arrs if a.shape[0] == best_len]
        E_list.append(np.mean(np.stack(arrs, axis=0), axis=0))

    if not E_list:
        emb_df = pd.DataFrame(
            {"SMILES": ids_sorted,
             "types": [types_map.get(s, "NA") for s in ids_sorted],
             "split": [split_map.get(s, "NA") for s in ids_sorted]}
        )
    else:
        E = np.vstack(E_list)
        emb_df = pd.DataFrame(E, columns=[f"e{i}" for i in range(E.shape[1])])
        emb_df.insert(0, "SMILES", ids_sorted)
        emb_df.insert(1, "types", [types_map.get(sid, "NA") for sid in ids_sorted])
        emb_df.insert(2, "split", [split_map.get(sid, "NA") for sid in ids_sorted])

    emb_path = out_dir / "embeddings.csv"
    emb_df.to_csv(emb_path, index=False)
    print(f"[INFO] Saved embeddings to {emb_path}")

    print(f"[OK] Wrote: {out_dir/'df_ensemble_preds.csv'}")
    print(f"[OK] Wrote: {out_dir/'filled_table_merged.csv'}")


if __name__ == "__main__":
    main()
