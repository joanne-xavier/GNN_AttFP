#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from omegaconf import OmegaConf
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# use your config composer
from src.config import load_cfg


def _find_params_yaml(start: Path) -> Path:
    """Find nearest params.yaml starting at `start` and walking up."""
    cur = start.resolve()
    for p in [cur, *cur.parents]:
        c = p / "params.yaml"
        if c.exists():
            return c
    raise FileNotFoundError("Could not find params.yaml from current directory or parents.")


def main() -> None:
    # ---- Compose config from your conf tree ----
    cfg_path = _find_params_yaml(Path.cwd())
    print(f"[INFO] Loading config (composed): {cfg_path}")
    cfg = load_cfg(cfg_path)  # <-- important: composes host/task/model
    print(OmegaConf.to_yaml(cfg))

    workdir = Path(cfg.host.workdir)
    task    = str(cfg.task.name)

    dataroot = workdir / "data" / task
    outroot  = workdir / "out" / task
    (outroot / "plots" / "parity").mkdir(parents=True, exist_ok=True)

    # ---- Load data ----
    df_raw   = pd.read_csv(dataroot / "df_raw.csv")
    df_preds = pd.read_csv(outroot / "df_ensemble_preds.csv")

    # ---- Props/units from composed cfg ----
    props = list(getattr(cfg.task, "props", []))
    units = list(getattr(cfg.task, "units", [])) if getattr(cfg.task, "units", None) else []
    if not props:
        # fallback to columns present in both frames (excluding meta)
        props = [c for c in df_preds.columns if c not in ("SMILES", "type", "types", "split") and c in df_raw.columns]
    if len(units) < len(props):
        units += [""] * (len(props) - len(units))

    # ---- Align rows safely (inner join on SMILES) ----
    keep_meta = ["SMILES", "type", "types", "split"]
    dfj = pd.merge(
        df_raw[[c for c in keep_meta + props if c in df_raw.columns]],
        df_preds[[c for c in keep_meta + props if c in df_preds.columns]].add_suffix("_pred"),
        left_on="SMILES", right_on="SMILES_pred", how="inner"
    ).drop(columns=["SMILES_pred"])

    # prefer meta from raw if missing
    for col in ("type", "types", "split"):
        if col not in dfj.columns and f"{col}_pred" in dfj.columns:
            dfj.rename(columns={f"{col}_pred": col}, inplace=True)

    if dfj.empty:
        raise SystemExit("Join on SMILES produced 0 rows. Check inputs.")

    # ---- Arrays for plotting ----
    labels = dfj[props].to_numpy(dtype=float)
    preds  = dfj[[f"{p}_pred" for p in props]].to_numpy(dtype=float)

    # ---- Types for colors (prefer raw) ----
    if "types" in dfj.columns:
        tseries = dfj["types"].astype(str)
    elif "type" in dfj.columns:
        tseries = dfj["type"].astype(str)
    else:
        tseries = pd.Series(["NA"] * len(dfj))
    type_map = {t: i for i, t in enumerate(sorted(tseries.unique()))}
    inv_map  = {i: t for t, i in type_map.items()}
    types = tseries.map(type_map).to_numpy()

    # ---- Plot helper ----
    def plot_parity(labels_mat, preds_mat, types_vec, suffix: str):
        n_props = labels_mat.shape[1]
        if task == "all":
            fig, axes = plt.subplots(2, 3, figsize=(20, 10)); axes = axes.flatten(); fs = 10
        elif task in ["multi"]:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6)); axes = axes.flatten(); fs = 13
        elif task in ["cmc", "awst", "pc20", "gamma"]:
            fig, ax = plt.subplots(figsize=(8, 8)); axes = [ax]; fs = 13
        else:
            fig, axes = plt.subplots(1, n_props, figsize=(6 * n_props, 6)); axes = np.array(axes).ravel(); fs = 12

        # collect a single, global legend after first subplot is drawn
        legend_handles, legend_labels = [], []

        for ix, pname in enumerate(props):
            ax = axes[ix]
            unit = units[ix] if ix < len(units) else ""
            mask = ~np.isnan(labels_mat[:, ix])
            y, yhat = labels_mat[mask, ix], preds_mat[mask, ix]
            n = len(y)

            if n > 1:
                mae = mean_absolute_error(y, yhat)
                rmse = root_mean_squared_error(y, yhat)
                r2   = r2_score(y, yhat)
                ally = np.concatenate([y, yhat], axis=0)
                lim = [float(np.floor(np.min(ally))), float(np.ceil(np.max(ally)))]
            else:
                mae = rmse = r2 = 0.0
                lim = [0.0, 1.0]

            # plot each type
            for u in np.unique(types_vec):
                m = types_vec[mask] == u
                ax.scatter(y[m], yhat[m], alpha=0.8, label=f"{inv_map.get(int(u), str(u))}")

            # after ALL scatters on first axis, harvest unique legend entries
            if ix == 0:
                h, l = ax.get_legend_handles_labels()
                for hh, ll in zip(h, l):
                    if ll not in legend_labels:
                        legend_handles.append(hh)
                        legend_labels.append(ll)

            ax.set_xlim(lim); ax.set_ylim(lim)
            sns.regplot(x=lim, y=lim, ax=ax, color="grey", ci=None, scatter=False)

            unit_str = f" [{unit}]" if unit else ""
            ax.set_title(f"{pname}{unit_str} - {suffix} set")
            ax.set_xlabel(f"Experimental {pname}{unit_str}", fontsize=fs)
            ax.set_ylabel(f"Model {pname}{unit_str}", fontsize=fs)
            ax.text(lim[1], lim[0], f"RMSE = {rmse:.3f}\nMAE = {mae:.3f}\nR2 = {r2:.3f}\nn = {n}",
                    ha="right", va="bottom", fontsize=fs)

        if legend_handles:
            fig.legend(legend_handles, legend_labels, loc="upper left")
        fig.subplots_adjust(top=0.95, hspace=0.25, wspace=0.25)
        fig.tight_layout()

        outdir = (outroot / "plots") if suffix in {"train","valid","test","all"} else (outroot / "plots" / "parity")
        outdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(outdir / f"parity_plots_{suffix}.png", dpi=200)
        plt.close(fig)

    # ---- All ----
    plot_parity(labels, preds, types, suffix="all")

    # ---- Per split if available ----
    if "split" in dfj.columns:
        split_vals = dfj["split"].astype(str).values
        for split in ["tr_va", "test"]:
            idx = np.where(split_vals == split)[0]
            if idx.size:
                plot_parity(labels[idx], preds[idx], types[idx], suffix=split)


if __name__ == "__main__":
    main()
