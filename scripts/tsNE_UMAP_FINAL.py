####----t-SNE & UMAP Analysis Script-----####
####----References: - scikit-learn: PCA (sklearn.decomposition.PCA) and t-SNE (sklearn.manifold.TSNE)
  #https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
  #https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html
####---UMAP: umap-learn (McInnes, Healy, Melville)
  #https://umap-learn.readthedocs.io/en/latest/

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple
import inspect

import numpy as np
import pandas as pd

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

try:
    import umap
except Exception as e:
    raise RuntimeError("Please install 'umap-learn' (pip install umap-learn)") from e

from omegaconf import OmegaConf, DictConfig

#### --------- Matplotlib (For Paper Plots)---#####
mpl.rcParams.update({
    "savefig.dpi": 600, "figure.dpi": 110,
    "svg.fonttype": "none",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 11, "axes.titlesize": 14, "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.constrained_layout.use": True,
    "path.simplify": False,
})
DISCRETE_COLORS = list(plt.cm.tab10.colors)
CONTINUOUS_CMAP = "viridis"

# Availability Heatmap
AVAIL_CMAP = ListedColormap(["#f7fbff", "#3182bd"])
AVAIL_NORM = BoundaryNorm([-0.5, 0.5, 1.5], AVAIL_CMAP.N)

#####-------- config helpers ------#####
def _find_params_yaml(anchor: Path) -> Path | None:
    for base in (anchor.resolve(), *anchor.resolve().parents, Path.cwd().resolve(), *Path.cwd().resolve().parents):
        cand = base / "params.yaml"
        if cand.exists():
            return cand
    return None

def _maybe_get(cfg: DictConfig | dict, path: str, default=None):
    cur: Any = cfg
    for part in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, DictConfig):
            cur = cur.get(part, default)
        elif isinstance(cur, dict):
            cur = cur.get(part, default)
        else:
            return default
    return cur

def _resolve_selected_cfg(base_cfg: DictConfig, params_dir: Path) -> Tuple[DictConfig, Path, dict]:
    base_copy = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
    cfg = OmegaConf.merge(OmegaConf.create({}), base_copy)

    conf_root_raw = _maybe_get(base_copy, "config.conf_root", None)
    host_wd_raw   = _maybe_get(base_copy, "host.workdir", None)
    if isinstance(conf_root_raw, str) and "${host.workdir}" in conf_root_raw and not host_wd_raw:
        conf_root = (params_dir / "conf").resolve()
    elif conf_root_raw is None:
        conf_root = (params_dir / "conf").resolve()
    else:
        conf_root_str = conf_root_raw
        if "${host.workdir}" in conf_root_str and host_wd_raw:
            conf_root_str = conf_root_str.replace("${host.workdir}", str(host_wd_raw))
        conf_root = Path(conf_root_str).expanduser().resolve()

    debug = {"conf_root": str(conf_root), "merged": {}}

    sel = _maybe_get(base_copy, "config.select", {}) or {}
    for key in ("host", "task", "model"):
        rel = sel.get(key)
        if not rel:
            continue
        cfg_path = (conf_root / rel).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"[config.select.{key}] file not found: {cfg_path}\n(conf_root={conf_root})")
        piece = OmegaConf.load(str(cfg_path))
        if key not in piece:
            piece = OmegaConf.create({key: piece})
        cfg = OmegaConf.merge(cfg, piece)
        debug["merged"][key] = str(cfg_path)

    if _maybe_get(cfg, "task.name", None) is None and sel.get("task"):
        OmegaConf.update(cfg, "task.name", Path(sel["task"]).stem, merge=True)

    final_host = _maybe_get(cfg, "host.workdir", None)
    final_conf_root = _maybe_get(cfg, "config.conf_root", None)
    if isinstance(final_conf_root, str) and "${host.workdir}" in final_conf_root and final_host:
        final_conf_root = final_conf_root.replace("${host.workdir}", str(final_host))
        OmegaConf.update(cfg, "config.conf_root", final_conf_root, merge=True)
        conf_root = Path(final_conf_root).expanduser().resolve()

    cfg_resolved = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    return cfg_resolved, conf_root, debug

#######-----------diagnostics + cleaning ----------######
def _save_svg(fig: plt.Figure, out_svg: Path):
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def _canonicalise_split(col: pd.Series) -> pd.Series:
    if col.isna().all():
        return col
    c = col.astype(str).str.lower().str.strip()
    if c.isin({"tr_va", "test"}).all():
        return c
    mapping = {"train": "tr_va", "training": "tr_va", "val": "tr_va", "valid": "tr_va",
               "validation": "tr_va", "dev": "tr_va", "test": "test", "te": "test"}
    return c.map(lambda x: mapping.get(x, "tr_va"))

def _availability_matrix(df: pd.DataFrame, props: List[str]) -> pd.DataFrame:
    return df[props].apply(pd.to_numeric, errors="coerce").notna().astype(int)

def diagnose_embeddings(df_emb_cols: pd.DataFrame, tabs_dir: Path) -> None:
    """Save per-column and per-row diagnostics for embedding NaNs/non-finites (robust to object dtypes)."""
    num = df_emb_cols.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    isnan_bool = np.isnan(num)
    isfinite_bool = np.isfinite(num)

    nan_ratio = pd.Series(isnan_bool.mean(axis=0), index=df_emb_cols.columns, name="nan_ratio")
    nonfinite_ratio = pd.Series((~isfinite_bool).mean(axis=0), index=df_emb_cols.columns, name="nonfinite_ratio")
    nan_ratio.to_csv(tabs_dir / "embedding_nan_ratio_by_column.csv", header=True)
    nonfinite_ratio.to_csv(tabs_dir / "embedding_nonfinite_ratio_by_column.csv", header=True)

    row_nonfinite = pd.Series((~isfinite_bool).any(axis=1), name="row_has_nonfinite")
    row_nonfinite.to_csv(tabs_dir / "embedding_row_nonfinite_flags.csv", header=True, index=True)

def clean_embeddings_with_fallback(
    merged: pd.DataFrame,
    embed_cols: List[str],
    *,
    tabs_dir: Path,
    dead_col_nan_threshold: float = 0.99,
    impute_if_too_sparse: bool = False,
    min_rows_after_clean: int = 1,
) -> Tuple[pd.DataFrame, List[str]]:
    diagnose_embeddings(merged[embed_cols], tabs_dir)

    # Drop dead columns
    col_nan_ratio = merged[embed_cols].apply(pd.to_numeric, errors="coerce").isna().mean()
    keep_cols = col_nan_ratio[col_nan_ratio < dead_col_nan_threshold].index.tolist()
    dropped_cols = [c for c in embed_cols if c not in keep_cols]
    if dropped_cols:
        print(f"[CLEAN] Dropping {len(dropped_cols)} embedding cols (>= {dead_col_nan_threshold*100:.1f}% NaN): {dropped_cols[:8]}{'...' if len(dropped_cols)>8 else ''}")
    if len(keep_cols) == 0:
        raise RuntimeError("All embedding columns were dropped as 'dead'.")
    embed_cols = keep_cols

    # Strict row-drop
    arr = merged[embed_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    mask_finite = np.isfinite(arr).all(axis=1)
    n_dropped = int((~mask_finite).sum())
    if n_dropped > 0:
        print(f"[CLEAN] Strict drop: removing {n_dropped} rows with any non-finite embedding values.")
    merged_strict = merged.loc[mask_finite].copy()
    if len(merged_strict) >= min_rows_after_clean:
        return merged_strict, embed_cols

    # Fallback
    if not impute_if_too_sparse:
        raise ValueError(
            f"After strict cleaning, only {len(merged_strict)} rows remain (< {min_rows_after_clean}). "
            "Enable tsne_umap.impute_if_too_sparse or lower tsne_umap.min_rows_after_clean."
        )
    print(f"[CLEAN][IMPUTE] Strict cleaning left {len(merged_strict)} rows; applying median imputation...")
    imputed = merged.copy()
    num_block = imputed[embed_cols].apply(pd.to_numeric, errors="coerce")
    medians = num_block.median(axis=0, skipna=True)
    imputed[embed_cols] = num_block.fillna(medians)
    arr2 = imputed[embed_cols].to_numpy(dtype=float)
    mask2 = np.isfinite(arr2).all(axis=1)
    if (~mask2).sum() > 0:
        print(f"[CLEAN][IMPUTE] Removing {(~mask2).sum()} rows with ±inf after imputation.")
    imputed = imputed.loc[mask2].copy()
    if len(imputed) == 0:
        raise ValueError("After imputation and removing ±inf, 0 rows remain — cannot proceed.")
    print(f"[CLEAN][IMPUTE] Proceeding with {len(imputed)} rows after imputation.")
    return imputed, embed_cols


#####---------- plotting helpers ---------#########
def _scatter_single(X: np.ndarray, color: pd.Series, title: str, label: str, out_svg: Path, point_size: float = 24.0, alpha: float = 0.9):
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    x, y = X[:, 0], X[:, 1]

    if pd.api.types.is_numeric_dtype(color) and color.nunique(dropna=True) > 20:
        v = pd.to_numeric(color, errors="coerce"); m = v.notna().to_numpy()
        sc = ax.scatter(x[m], y[m], c=v[m].to_numpy(), s=point_size, alpha=alpha,
                        cmap=CONTINUOUS_CMAP, linewidths=0, edgecolors="none")
        cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(label)
    else:
        vals = color.fillna("NA").astype(str)
        cats = sorted(vals.unique().tolist(), key=str)
        colors = (DISCRETE_COLORS * ((len(cats)//len(DISCRETE_COLORS))+1))[:len(cats)]
        for i, cat in enumerate(cats):
            m = (vals == cat).to_numpy()
            ax.scatter(x[m], y[m], s=point_size, alpha=alpha, label=str(cat),
                       color=colors[i], linewidths=0, edgecolors="none")
        lg = ax.legend(title=label, loc="best", frameon=False, markerscale=1.2)
        if lg: lg.set_draggable(True)

    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.set_title(title)
    _save_svg(fig, out_svg)

def _grid_four(fig_title: str, panels: List[tuple], X: np.ndarray, out_svg: Path, point_size: float = 24.0, alpha: float = 0.9):
    n = len(panels)
    if n == 0: return
    rows, cols = (2, 2) if n >= 4 else (1, n)
    fig, axes = plt.subplots(rows, cols, figsize=(13.0, 9.8), constrained_layout=True)
    axes = np.array(axes).reshape(-1)
    for ax, (kind, ttl, series, lab) in zip(axes, panels):
        x, y = X[:, 0], X[:, 1]
        if kind == "disc":
            vals = series.fillna("NA").astype(str)
            cats = sorted(vals.unique().tolist(), key=str)
            colors = (DISCRETE_COLORS * ((len(cats)//len(DISCRETE_COLORS))+1))[:len(cats)]
            for i, cat in enumerate(cats):
                m = (vals == cat).to_numpy()
                ax.scatter(x[m], y[m], s=point_size, alpha=alpha, label=str(cat),
                           color=colors[i], linewidths=0, edgecolors="none")
            ax.legend(title=lab, loc="best", frameon=False, markerscale=1.1)
        else:
            v = pd.to_numeric(series, errors="coerce"); m = v.notna().to_numpy()
            sc = ax.scatter(x[m], y[m], c=v[m].to_numpy(), s=point_size, alpha=alpha,
                            cmap=CONTINUOUS_CMAP, linewidths=0, edgecolors="none")
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04).set_label(lab)
        ax.set_xlabel("Dim 1"); ax.set_ylabel("Dim 2"); ax.set_title(ttl)
    for j in range(len(panels), len(axes)): axes[j].axis("off")
    fig.suptitle(fig_title, y=0.99)
    _save_svg(fig, out_svg)


######------------- t-SNE compatibility shim ----------#######
def make_tsne(perplexity: float, max_or_n_iter: int, seed: int):
    """Instantiate TSNE across sklearn versions (handles n_iter vs max_iter; use numeric learning_rate)."""
    params = inspect.signature(TSNE.__init__).parameters
    kwargs = dict(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=seed,
        metric="euclidean",
        learning_rate=200.0,
    )
    if "n_iter" in params:
        kwargs["n_iter"] = max_or_n_iter
    elif "max_iter" in params:
        kwargs["max_iter"] = max_or_n_iter
    return TSNE(**kwargs)


######------------ main --------######
def main():
    here = Path(__file__).parent
    params_path = _find_params_yaml(here)
    if params_path is None:
        raise FileNotFoundError("Could not locate params.yaml (searched from script dir and CWD).")

    base_cfg = OmegaConf.load(str(params_path))
    cfg, conf_root, dbg = _resolve_selected_cfg(base_cfg, params_path.parent)

    print("[CONFIG]")
    print("  params.yaml     :", params_path)
    print("  conf_root       :", conf_root)
    for k, v in (dbg.get("merged") or {}).items():
        print(f"  merged {k:5s}   :", v)

    host_wd = Path(str(_maybe_get(cfg, "host.workdir", ""))).expanduser().resolve()
    if not host_wd.exists():
        raise FileNotFoundError(f"host.workdir not found: {host_wd}")

    task_name = str(_maybe_get(cfg, "task.name",
                     Path(str(_maybe_get(cfg, "config.select.task", "task/multi.yaml"))).stem))
    sec = _maybe_get(cfg, "tsne_umap", {}) or {}

    def _abs_from_host(p: str | Path) -> Path:
        p = Path(str(p)).expanduser()
        return p if p.is_absolute() else (host_wd / p).resolve()

    dataset_file = _abs_from_host(sec.get("dataset_file", host_wd / "data" / task_name / "df_raw.csv"))
    embedding_csv = _abs_from_host(sec.get("embedding_csv", host_wd / "out" / task_name / "embeddings.csv"))
    outdir        = _abs_from_host(sec.get("outdir",       host_wd / "out" / task_name / "tsne_umap_results"))
    if embedding_csv.name != "embeddings.csv":
        embedding_csv = embedding_csv.parent / "embeddings.csv"

    print("[PATHS]")
    print("  host.workdir   =", host_wd, "(from conf host file)")
    print("  dataset_file  =", dataset_file)
    print("  embedding_csv =", embedding_csv)
    print("  outdir        =", outdir)

    if not dataset_file.exists():
        raise FileNotFoundError(f"dataset_file not found: {dataset_file}")
    if not embedding_csv.exists():
        raise FileNotFoundError(f"embedding_csv not found: {embedding_csv}")

    figs_dir = outdir / "Figures"; figs_dir.mkdir(parents=True, exist_ok=True)
    tabs_dir = outdir / "Tables";  tabs_dir.mkdir(parents=True, exist_ok=True)

    # 3) Hyperparameters
    props: List[str] = list(sec.get("properties", []))
    seed = int(sec.get("seed", 42))
    pca_dims = int(sec.get("pca_dims", 10))
    tsne_perp = float(_maybe_get(cfg, "tsne_umap.tsne.perplexity", 30.0))
    tsne_iter = int(_maybe_get(cfg, "tsne_umap.tsne.iter", 1000))
    umap_neighbors = int(_maybe_get(cfg, "tsne_umap.umap.n_neighbors", 15))
    umap_min_dist = float(_maybe_get(cfg, "tsne_umap.umap.min_dist", 0.1))
    umap_metric = str(_maybe_get(cfg, "tsne_umap.umap.metric", "euclidean"))
    embedding_key = str(sec.get("embedding_key", "SMILES"))

    # Plot style knobs
    point_size = float(_maybe_get(cfg, "tsne_umap.plot.point_size", 24.0))
    alpha = float(_maybe_get(cfg, "tsne_umap.plot.alpha", 0.9))

    df_head = pd.read_csv(dataset_file, nrows=1)
    yaml_class = str(sec.get("class_col", "")).strip() if sec else ""
    candidates = [c for c in [yaml_class, "Surfactant_Type", "type", "Type", "SurfactantType"] if c]
    class_col = next((c for c in candidates if c in df_head.columns), None)
    split_col = "split"

    # 4) Read + merge
    df_raw = pd.read_csv(dataset_file)
    df_emb = pd.read_csv(embedding_csv)

    if embedding_key not in df_emb.columns:
        raise KeyError(f"embedding_key '{embedding_key}' not found in {embedding_csv}")
    if embedding_key not in df_raw.columns:
        raise KeyError(f"ID column '{embedding_key}' not found in dataset_file: {dataset_file}")

    embed_cols = [c for c in df_emb.columns if c != embedding_key]
    if len(embed_cols) == 0:
        raise RuntimeError("No embedding columns found in embeddings.csv")

    merged = pd.merge(
        df_raw,
        df_emb.rename(columns={embedding_key: embedding_key}),
        on=embedding_key,
        how="inner",
        validate="one_to_one",
    )

    if split_col in merged.columns:
        merged[split_col] = _canonicalise_split(merged[split_col])
    else:
        merged[split_col] = "tr_va"

    dead_col_nan_threshold = float(_maybe_get(cfg, "tsne_umap.dead_col_nan_threshold", 0.99))
    impute_if_too_sparse   = bool(_maybe_get(cfg, "tsne_umap.impute_if_too_sparse", False))
    min_rows_after_clean   = int(_maybe_get(cfg, "tsne_umap.min_rows_after_clean", 1))

    merged, embed_cols = clean_embeddings_with_fallback(
        merged,
        embed_cols,
        tabs_dir=tabs_dir,
        dead_col_nan_threshold=dead_col_nan_threshold,
        impute_if_too_sparse=impute_if_too_sparse,
        min_rows_after_clean=min_rows_after_clean,
    )

    # 6) Save merged table
    merged.to_csv(tabs_dir / "merged_embeddings.csv", index=False)

    props = [p for p in props if p in merged.columns]
    if len(props) > 0:
        avail = _availability_matrix(merged, props)
        avail.to_csv(tabs_dir / "availability_matrix.csv")
        counts = avail.sum(axis=0).sort_values(ascending=False)
        counts.to_csv(tabs_dir / "availability_counts.csv", header=["count"])

        if len(merged) > 0:
            # Bar
            fig, ax = plt.subplots(figsize=(8.8, 4.4))
            bars = ax.bar(counts.index, counts.values, alpha=0.95)
            ax.bar_label(bars, padding=2, fmt="%d")
            ax.set_ylabel("Count"); ax.set_title("Data availability per property")
            plt.xticks(rotation=15, ha="right")
            _save_svg(fig, figs_dir / "availability_counts.svg")

            # Heatmap: downsample very tall matrices and keep colours crisp for 0/1
            max_rows = int(_maybe_get(cfg, "tsne_umap.max_rows_heatmap", 4000))
            max_height_in = float(_maybe_get(cfg, "tsne_umap.max_heatmap_height_in", 25.0))
            base_height_per_1k = float(_maybe_get(cfg, "tsne_umap.height_in_per_1000_rows", 1.2))

            avail_plot = avail
            n_rows = len(avail_plot)
            if n_rows > max_rows:
                stride = int(np.ceil(n_rows / max_rows))
                avail_plot = avail_plot.iloc[::stride, :]
                n_rows = len(avail_plot)
                print(f"[HEATMAP] Downsampled rows by stride={stride} to {n_rows} for plotting.")

            width_in  = min(1.2 * len(props) + 3, 16)
            height_in = min((n_rows / 1000.0) * base_height_per_1k + 3.0, max_height_in)

            fig, ax = plt.subplots(figsize=(width_in, height_in))
            im = ax.imshow(avail_plot.values, aspect="auto",
                           cmap=AVAIL_CMAP, norm=AVAIL_NORM, interpolation="nearest")
            ax.set_yticks([])
            ax.set_xticks(range(len(props))); ax.set_xticklabels(props, rotation=30, ha="right")
            ax.set_title("Availability matrix (1 = present, 0 = missing)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            _save_svg(fig, figs_dir / "availability_heatmap.svg")

        num_df = merged[props].apply(pd.to_numeric, errors="coerce")
        num_df.corr(method="pearson", min_periods=3).to_csv(tabs_dir / "correlations.csv")

    # 8) PCA → t-SNE / UMAP
    X = merged[embed_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if X.shape[0] < 1:
        raise ValueError(
            "No rows available for PCA after cleaning. "
            "Consider enabling tsne_umap.impute_if_too_sparse or relaxing min_rows_after_clean."
        )
    k = max(2, min(pca_dims, X.shape[1]))
    X_pca = PCA(n_components=k, random_state=seed).fit_transform(X)

    tsne = make_tsne(perplexity=tsne_perp, max_or_n_iter=tsne_iter, seed=seed)
    X_tsne = tsne.fit_transform(X_pca)

    X_umap = umap.UMAP(
        n_components=2, n_neighbors=umap_neighbors, min_dist=umap_min_dist,
        metric=umap_metric, random_state=seed, init="spectral", verbose=False
    ).fit_transform(X_pca)

    # 9) Save coords
    merged_coords = merged.copy()
    merged_coords["tsne_x"], merged_coords["tsne_y"] = X_tsne[:, 0], X_tsne[:, 1]
    merged_coords["umap_x"], merged_coords["umap_y"] = X_umap[:, 0], X_umap[:, 1]
    outdir.mkdir(parents=True, exist_ok=True)
    merged_coords.to_csv(outdir / "merged_with_coords.csv", index=False)

    # 10) Plots
    if class_col and class_col in merged.columns:
        _scatter_single(X_tsne, merged[class_col], "t-SNE (by type)", class_col, figs_dir / "tsne_by_class.svg", point_size, alpha)
        _scatter_single(X_umap, merged[class_col], "UMAP (by type)", class_col, figs_dir / "umap_by_class.svg", point_size, alpha)
    else:
        print("[INFO] class_col not present; skipping class-colour plots.")

    if "split" in merged.columns:
        _scatter_single(X_tsne, merged["split"], "t-SNE (by split)", "split", figs_dir / "tsne_by_split.svg", point_size, alpha)
        _scatter_single(X_umap, merged["split"], "UMAP (by split)", "split", figs_dir / "umap_by_split.svg", point_size, alpha)

    for p in props:
        vec = pd.to_numeric(merged[p], errors="coerce")
        if vec.notna().sum() < 5:
            print(f"[INFO] Skipping '{p}' (insufficient numeric values).")
            continue
        _scatter_single(X_tsne, vec, f"t-SNE — by {p}", p, figs_dir / f"tsne_{p}.svg", point_size, alpha)
        _scatter_single(X_umap, vec, f"UMAP — by {p}", p, figs_dir / f"umap_{p}.svg", point_size, alpha)

    canonical = [c for c in ["pCMC", "Gamma_max", "AW_ST_CMC", "pC20"] if c in merged.columns]
    panels_tsne, panels_umap = [], []
    if class_col and class_col in merged.columns:
        panels_tsne.append(("disc", "t-SNE — by type", merged[class_col], class_col))
        panels_umap.append(("disc", "UMAP — by type", merged[class_col], class_col))
    for nm in canonical:
        panels_tsne.append(("cont", f"t-SNE — by {nm}", pd.to_numeric(merged[nm], errors="coerce"), nm))
        panels_umap.append(("cont", f"UMAP — by {nm}", pd.to_numeric(merged[nm], errors="coerce"), nm))
    if panels_tsne:
        _grid_four("TSNE — multi — by type", panels_tsne[:4], X_tsne, figs_dir / "tsne_grid_by_type.svg", point_size, alpha)
    if panels_umap:
        _grid_four("UMAP — multi — by type", panels_umap[:4], X_umap, figs_dir / "umap_grid_by_type.svg", point_size, alpha)

    if len(props) >= 3:
        ts_panels = [("cont", f"t-SNE — by {p}", pd.to_numeric(merged[p], errors="coerce"), p) for p in props[:4]]
        um_panels = [("cont", f"UMAP — by {p}", pd.to_numeric(merged[p], errors="coerce"), p) for p in props[:4]]
        _grid_four("t-SNE — multi (properties)", ts_panels, X_tsne, figs_dir / "tsne_grid_by_props.svg", point_size, alpha)
        _grid_four("UMAP — multi (properties)", um_panels, X_umap, figs_dir / "umap_grid_by_props.svg", point_size, alpha)

    print(f"[OK] SVGs → {figs_dir} | CSVs → {tabs_dir} | Coords → {outdir/'merged_with_coords.csv'}")


if __name__ == "__main__":
    main()
