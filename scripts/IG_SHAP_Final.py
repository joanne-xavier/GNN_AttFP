#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IG + DeepLiftShap analysis (params-driven, SVG-only).

Reads from params.yaml:
  host.workdir
  config.conf_root, config.select.{host,task,model}
  task.name
  analysis:
    method: both|ig|dls
    split: train|val|test
    props: all (currently uses all dataset properties)
    ig:   {steps: 128, baseline: mean|zeros (ignored -> zeros for reproducibility)}
    dls:  {k: 8, baseline: mean, target: prediction}
    multi: {top_error_k: 50, by_type: true}
    viz:  {top_atoms: 3, top_bonds: 3}
    outdir: ${host.workdir}/out/${task.name}/IG_DLS_Results

Outputs:
  <outdir>/
    RDKit/ mol_XXXX.svg                 (IG highlights per molecule)
    Figures/
      elementwise_IG_overall.svg
      elementwise_IG_bytype.svg         (if by_type and type column present)
      elementwise_DLS_overall.svg
      elementwise_DLS_bytype.svg        (if by_type and type column present)
      top4_panel_<prop>.svg             (pure SVG grid)
    Tables/
      top10_errors_<prop>.csv
      elementwise_IG_overall.csv
      elementwise_DLS_overall.csv
      availability_by_type.csv          (if type column present)
      metrics_<prop>.json
    Summary/
      top10_errors_overall_sum_across_props.csv
      metrics_summary.json
"""

from __future__ import annotations

import os, json, importlib, pickle as _pickle, math, re, xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from omegaconf import OmegaConf, DictConfig
from torch_geometric.data import Data, Batch
from captum.attr import IntegratedGradients, DeepLiftShap
from tqdm import tqdm

# --- Make imports independent of where this script lives ---
import sys
def _find_params_yaml(start: Path) -> Path | None:
    # Walk up to filesystem root looking for params.yaml
    p = start.resolve()
    for parent in [p, *p.parents]:
        cand = parent / "params.yaml"
        if cand.exists():
            return cand
    return None

# Try CWD first (so "python /any/path/script.py" works), then script dir
params_path = _find_params_yaml(Path.cwd()) or _find_params_yaml(Path(__file__).parent)
if params_path is None:
    raise FileNotFoundError("Could not locate params.yaml starting from CWD or script directory.")

cfg = OmegaConf.load(str(params_path))
host_wd = cfg.get("host", {}).get("workdir", None)
if not host_wd:
    raise RuntimeError("host.workdir is not set in params.yaml")

PROJECT_ROOT = Path(host_wd).expanduser().resolve()
SRC_DIR = PROJECT_ROOT / "src"

# Put both the project root and src/ on sys.path (idempotent)
for p in (PROJECT_ROOT, SRC_DIR):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

# ---- Local project ----
from src.dataloader import SurfProDB
try:
    from src.model import AttentiveFPModel as _DefaultModel
except Exception:
    _DefaultModel = None

# ---- RDKit (for molecule SVGs) ----
try:
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKit_AVAILABLE = True
except Exception:
    RDKit_AVAILABLE = False

# ===== Journal SVG style =====
mpl.rcParams.update({
    "savefig.dpi": 600, "figure.dpi": 110,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "figure.constrained_layout.use": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.2, "grid.linestyle": "-",
    "lines.linewidth": 1.2,
    "path.simplify": False,
})
mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=plt.cm.tab10.colors)

def _save_svg(fig: plt.Figure, path_svg: Path):
    path_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_svg, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def _inject_svg_css(svg_text: str, font_family: str = "DejaVu Sans") -> str:
    style = ("<style type='text/css'>"
             f"text, tspan {{ font-family: '{font_family}', 'DejaVu Sans', Arial, Helvetica, sans-serif; }}"
             "path, line, polyline, polygon, rect, circle { shape-rendering: geometricPrecision; }"
             "</style>")
    return re.sub(r"(<svg[^>]*>)", r"\1" + style, svg_text, count=1)

# ===== Config helpers =====
def _maybe_get(cfg: Any, path: str, default=None):
    cur = cfg
    for part in path.split("."):
        if cur is None: return default
        if isinstance(cur, DictConfig): cur = cur.get(part, default)
        elif isinstance(cur, dict): cur = cur.get(part, default)
        else: return default
    return cur

def _read_yaml(path: Path) -> DictConfig: return OmegaConf.load(str(path))

def _resolve_selected_cfg(base_cfg: DictConfig, params_dir: Path) -> DictConfig:
    """Merge params.yaml with selected conf files (host/task/model)."""
    base_copy = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
    cfg = OmegaConf.merge(OmegaConf.create({}), base_copy)

    conf_root = _maybe_get(base_copy, "config.conf_root", None)
    host_wd   = _maybe_get(base_copy, "host.workdir", None)
    if conf_root is None: conf_root = str(params_dir / "conf")
    if isinstance(conf_root, str) and "${host.workdir}" in conf_root and host_wd:
        conf_root = conf_root.replace("${host.workdir}", str(host_wd))
    conf_root = Path(str(conf_root)).expanduser().resolve()

    sel = _maybe_get(base_copy, "config.select", {}) or {}
    for key in ("host", "task", "model"):
        rel = sel.get(key)
        if not rel: continue
        p = (conf_root / rel).resolve()
        if not p.exists(): raise FileNotFoundError(f"Selected config '{key}' not found: {p}")
        piece = _read_yaml(p)
        if key not in piece: piece = OmegaConf.create({key: piece})
        cfg = OmegaConf.merge(cfg, piece)

    if _maybe_get(cfg, "task.name", None) is None and sel.get("task"):
        OmegaConf.update(cfg, "task.name", Path(sel["task"]).stem, merge=True)
    return cfg

def _import_from_string(qualname: str):
    if ":" not in qualname: raise ValueError("model.class must be 'pkg.module:Class'")
    mod, cls = qualname.split(":", 1)
    return getattr(importlib.import_module(mod), cls)

def _build_model_from_cfg(cfg: DictConfig, propnames: List[str], in_channels: int, edge_dim: int) -> nn.Module:
    m = _maybe_get(cfg, "model", {}) or {}
    cls_path = m.get("class", None)
    kwargs = dict(m.get("kwargs", {}))
    for k in ("hidden_channels","out_channels","num_layers","num_timesteps","dropout"):
        if k in m and k not in kwargs: kwargs[k] = m[k]
    kwargs.setdefault("props", propnames)
    kwargs.setdefault("in_channels", in_channels)
    kwargs.setdefault("edge_dim", edge_dim)
    if cls_path: return _import_from_string(cls_path)(**kwargs)
    if _DefaultModel is None: raise RuntimeError("No model class available.")
    return _DefaultModel(**kwargs)

def _find_checkpoint(task_dir: Path) -> Path:
    models_dir = task_dir / "models"
    pts = sorted(models_dir.glob("model*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
    cks = sorted(models_dir.rglob("*.ckpt"), key=lambda x: x.stat().st_mtime, reverse=True)
    if pts and (not cks or pts[0].stat().st_mtime >= cks[0].stat().st_mtime): return pts[0]
    if cks: return cks[0]
    raise FileNotFoundError(f"No checkpoints under {models_dir}")

class _RedirectingUnpickler(_pickle.Unpickler):
    def find_class(self, module, name):
        if name == "DataSplit":
            from src.dataloader import DataSplit as _DS; return _DS
        if name == "SurfProDB":
            from src.dataloader import SurfProDB as _SP; return _SP
        return super().find_class(module, name)

def _load_pickle_robust(path: Path):
    with open(path, "rb") as f:
        try: return _pickle.load(f)
        except Exception:
            f.seek(0); return _RedirectingUnpickler(f).load()

# ===== Small utils =====
def _graph_components(g: Data):
    b = Batch.from_data_list([g])
    return b.x, b.batch, b.edge_index, getattr(b, "edge_attr", None)

def _pick_type_col(df: pd.DataFrame) -> Optional[str]:
    for col in ("Surfactant_Type", "type", "Type", "types"):  # prefer your standard
        if col in df.columns: return col
    return None

def _metrics_dict(y_true, y_pred) -> Dict[str, float]:
    from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    m = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(m): return {"n": 0, "mae": None, "rmse": None, "r2": None}
    yt, yp = yt[m], yp[m]
    return {
        "n": int(yt.size),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)),
    }

# ===== Captum forward wrapper =====
class PerGraphForward(nn.Module):
    def __init__(self, model: nn.Module, prop_idx: int,
                 batch_index_fixed: torch.Tensor, edge_index_fixed: torch.Tensor,
                 *, attr_on: str = "both",
                 fixed_x: Optional[torch.Tensor] = None,
                 fixed_edge_attr: Optional[torch.Tensor] = None):
        super().__init__()
        assert attr_on in {"both","node","edge"}
        self.model, self.prop_idx, self.attr_on = model, prop_idx, attr_on
        self.register_buffer("batch_index_fixed", batch_index_fixed.detach())
        self.register_buffer("edge_index_fixed", edge_index_fixed.detach())
        self.N = int(batch_index_fixed.numel()); self.E = int(edge_index_fixed.size(1))
        if fixed_x is not None: self.register_buffer("fixed_x", fixed_x.detach())
        else: self.fixed_x = None
        if fixed_edge_attr is not None: self.register_buffer("fixed_edge_attr", fixed_edge_attr.detach())
        else: self.fixed_edge_attr = None

    def _replicate_edge_index(self, r: int, device) -> torch.Tensor:
        if r == 1: return self.edge_index_fixed.to(device)
        return torch.cat([self.edge_index_fixed + k*self.N for k in range(r)], dim=1).to(device)

    def forward(self, *inputs):
        if self.attr_on == "both":
            x, edge_attr = inputs
            r = int(x.size(0)) // self.N
            if (edge_attr.size(0) // self.E) != r: raise RuntimeError("Replicated batch mismatch.")
            batch_vec = torch.arange(r, device=x.device, dtype=self.batch_index_fixed.dtype).repeat_interleave(self.N)
            b = Batch(); b.x = x; b.batch = batch_vec; b.edge_index = self._replicate_edge_index(r, x.device); b.edge_attr = edge_attr
            return self.model(b)[:, self.prop_idx]
        elif self.attr_on == "node":
            (x,) = inputs; r = int(x.size(0)) // self.N
            if self.fixed_edge_attr is None: raise RuntimeError("node mode needs fixed_edge_attr")
            batch_vec = torch.arange(r, device=x.device, dtype=self.batch_index_fixed.dtype).repeat_interleave(self.N)
            b = Batch(); b.x = x; b.batch = batch_vec; b.edge_index = self._replicate_edge_index(r, x.device)
            b.edge_attr = self.fixed_edge_attr if r == 1 else self.fixed_edge_attr.repeat((r,1))
            return self.model(b)[:, self.prop_idx]
        else:
            (edge_attr,) = inputs; r = int(edge_attr.size(0)) // self.E
            if self.fixed_x is None: raise RuntimeError("edge mode needs fixed_x")
            x_rep = self.fixed_x if r == 1 else self.fixed_x.repeat((r,1))
            batch_vec = torch.arange(r, device=edge_attr.device, dtype=self.batch_index_fixed.dtype).repeat_interleave(self.N)
            b = Batch(); b.x = x_rep; b.batch = batch_vec; b.edge_index = self._replicate_edge_index(r, edge_attr.device); b.edge_attr = edge_attr
            return self.model(b)[:, self.prop_idx]

# ===== RDKit rendering =====
def _rdkit_save_single_svg(
    smi: str,
    node_attr: torch.Tensor,
    edge_attr: Optional[torch.Tensor],
    g: Optional[Data],
    out_svg: Path,
    *,
    top_atoms: int = 9999,
    top_bonds: int = 9999,
):
    if not RDKit_AVAILABLE or not smi: return
    mol = Chem.MolFromSmiles(smi)
    if mol is None: return

    # Per-atom scores
    atom_scores = node_attr.abs().sum(dim=1).detach().cpu().numpy()
    atom_order = np.argsort(-atom_scores) if atom_scores.size else np.array([], dtype=int)
    keep_atoms = set(atom_order[:min(top_atoms, atom_scores.size)])
    atom_norm = (atom_scores / (atom_scores.max() + 1e-12)) if atom_scores.size else np.array([])

    # Bond scores (collapse directions)
    bond_strength: Dict[int, float] = {}
    if edge_attr is not None and g is not None and getattr(g, "edge_index", None) is not None:
        e_scores = edge_attr.abs().sum(dim=1).detach().cpu().numpy()
        ei = g.edge_index.detach().cpu().numpy()
        E = ei.shape[1]
        for e in range(E):
            a, b = int(ei[0, e]), int(ei[1, e])
            if a == b: continue
            bnd = mol.GetBondBetweenAtoms(a, b)
            if bnd is None: continue
            bidx = int(bnd.GetIdx())
            bond_strength[bidx] = bond_strength.get(bidx, 0.0) + float(e_scores[e])
    if bond_strength:
        sorted_bonds = sorted(bond_strength.items(), key=lambda kv: -kv[1])
        top_bond_items = sorted_bonds[:min(top_bonds, len(sorted_bonds))]
        mx = max(v for _, v in top_bond_items) + 1e-12
        bond_strength = {int(k): (v / mx) for k, v in top_bond_items}
    else:
        bond_strength = {}

    # Draw direct to SVG (vector)
    W, H = 920, 660
    dsvg = rdMolDraw2D.MolDraw2DSVG(W, H)
    opts = dsvg.drawOptions()
    opts.padding = 0.05
    opts.bondLineWidth = 2
    if hasattr(opts, "fixedBondLength"): opts.fixedBondLength = 28
    if hasattr(opts, "useBWAtomPalette"): opts.useBWAtomPalette = True
    if hasattr(opts, "atomPalette"):
        for a in mol.GetAtoms():
            opts.atomPalette[int(a.GetAtomicNum())] = (0.0, 0.0, 0.0)
    if hasattr(opts, "highlightBondWidthMultiplier"): opts.highlightBondWidthMultiplier = 14
    opts.additionalAtomLabelPadding = 0.0
    opts.backgroundColour = (1, 1, 1)

    atom_high = [int(i) for i in sorted(list(keep_atoms))
                 if atom_norm.size and float(atom_norm[int(i)]) > 0.0]
    bond_high = [int(i) for i in bond_strength.keys()]
    atom_colors = {int(i): (float(atom_norm[int(i)]), 0.0, 0.0) for i in atom_high}     # red
    bond_colors = {int(i): (0.0, 0.0, float(bond_strength[int(i)])) for i in bond_high} # blue
    atom_radii  = {int(i): 0.3 + 0.6 * float(atom_norm[int(i)]) for i in atom_high}

    rdMolDraw2D.PrepareAndDrawMolecule(
        dsvg, mol,
        highlightAtoms=atom_high,
        highlightBonds=bond_high,
        highlightAtomColors=atom_colors,
        highlightBondColors=bond_colors,
        highlightAtomRadii=atom_radii,
    )
    dsvg.FinishDrawing()
    svg = _inject_svg_css(dsvg.GetDrawingText())
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")

def _svg_panel_from_svgs(svg_paths: List[Path], titles: List[str], out_svg: Path, cols: int = 2):
    """Create a pure-SVG grid by placing child SVGs."""
    assert len(svg_paths) == len(titles) and len(svg_paths) > 0
    cols = max(1, cols); rows = math.ceil(len(svg_paths)/cols)
    # assume uniform size from first
    def _size(p: Path):
        root = ET.fromstring(p.read_text(encoding="utf-8"))
        w = float(re.findall(r'(\d+\.?\d*)', root.get("width","920"))[0])
        h = float(re.findall(r'(\d+\.?\d*)', root.get("height","660"))[0])
        return w, h
    W, H = _size(svg_paths[0])
    cell_w, cell_h, pad = W, H, 40.0
    total_w = cols*cell_w + (cols+1)*pad
    total_h = rows*(cell_h+26) + (rows+1)*pad  # title space

    # Root svg
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                      width=str(total_w), height=str(total_h))
    # Add each child svg as a <g> with inner markup
    for idx, p in enumerate(svg_paths):
        col = idx % cols; row = idx // cols
        x0 = pad + col*(cell_w + pad)
        y0 = pad + row*(cell_h + 26 + pad)
        # Title
        text = ET.SubElement(root, "text", x=str(x0), y=str(y0-6),
                             style="font-size:11px;font-family:DejaVu Sans")
        text.text = titles[idx]
        # Group for child
        g = ET.SubElement(root, "g", transform=f"translate({x0},{y0})")
        child = ET.fromstring(p.read_text(encoding="utf-8"))
        # move child contents into group
        for elem in list(child):
            g.append(elem)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_svg, encoding="utf-8", xml_declaration=False)

# ===== Element-wise tables + plots (SVG) =====
def _elementwise(
    node_attr_list: List[torch.Tensor],
    smiles_list: Sequence[str],
    types_list: Optional[Sequence[str]],
    out_dir_tables: Path,
    out_dir_figs: Path,
    title: str,
):
    if not RDKit_AVAILABLE:
        print("[WARN] RDKit not available; skipping element-wise plots.")
        return

    rows = []
    for na, smi, typ in zip(node_attr_list, smiles_list, types_list or ["All"]*len(smiles_list)):
        mol = Chem.MolFromSmiles(smi)
        if mol is None: continue
        per_atom_abs = na.abs().sum(dim=1).cpu().numpy()
        total = float(per_atom_abs.sum()) + 1e-12
        labels = [a.GetSymbol() for a in mol.GetAtoms()]
        for lab, frac in zip(labels, per_atom_abs / total):
            rows.append((typ, lab, float(frac)))
    if not rows: return
    df = pd.DataFrame(rows, columns=["type","elem","frac"])

    # Overall
    overall = df.groupby("elem")["frac"].mean().reset_index()
    overall["pct"] = 100.0 * overall["frac"]
    overall = overall.sort_values("pct", ascending=False)
    overall.to_csv(out_dir_tables / f"elementwise_{title}_overall.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    top = overall.head(12)
    bars = ax.bar(top["elem"], top["pct"])
    ax.set_ylabel("% attribution"); ax.set_xlabel("Element")
    ax.set_title(f"Element-wise ({title}) — overall")
    ax.set_ylim(0, max(5, 1.1 * top["pct"].max()))
    ax.bar_label(bars, fmt="%.1f", padding=2)
    _save_svg(fig, out_dir_figs / f"elementwise_{title}_overall.svg")

    # By-type
    if types_list is not None and len(set(types_list)) > 1:
        bytype = df.groupby(["type","elem"])["frac"].mean().reset_index()
        bytype["pct"] = 100.0 * bytype["frac"]
        bytype = bytype[bytype["elem"].isin(top["elem"])]
        pivot = bytype.pivot(index="elem", columns="type", values="pct").fillna(0.0)
        pivot = pivot.loc[top["elem"]]
        fig, ax = plt.subplots(figsize=(12, 4.8))
        elems = pivot.index.to_list()
        groups = pivot.columns.to_list()
        x = np.arange(len(elems)); width = 0.8 / max(1, len(groups))
        for k, g in enumerate(groups):
            ax.bar(x + (k - (len(groups)-1)/2)*width, pivot[g].values, width=width, label=str(g))
        ax.set_xticks(x, elems)
        ax.set_ylabel("% attribution")
        ax.set_title(f"Element-wise ({title}) — by type")
        ax.legend(ncol=min(4, len(groups)), frameon=False)
        _save_svg(fig, out_dir_figs / f"elementwise_{title}_bytype.svg")

# ===== Core attribution per property =====
def _attribute_property(
    model: nn.Module, graphs: List[Data], pidx: int, prop_name: str,
    y_true: Optional[List[Optional[float]]], smiles_list: List[str], types_list: Optional[List[str]],
    dirs: Dict[str, Path], ig_steps: int = 128, dls_k: int = 8,
    *, top_atoms: int = 6, top_bonds: int = 6
) -> Tuple[List[float], Optional[List[float]]]:
    # Predictions
    preds: List[float] = []
    with torch.no_grad():
        for g in graphs:
            x, bidx, eidx, eattr = _graph_components(g)
            b = Batch(); b.x = x; b.batch = torch.zeros_like(bidx); b.edge_index = eidx; b.edge_attr = eattr
            y = model(b)
            preds.append(float(y[0, pidx].item()))

    # Metrics + top errors
    abs_err_arr: Optional[np.ndarray] = None
    if y_true is not None and len(y_true) == len(preds):
        md = _metrics_dict(y_true, preds)
        (dirs["Tables"] / f"metrics_{prop_name}.json").write_text(json.dumps(md, indent=2))

        err = []
        for i, yt in enumerate(y_true):
            if yt is None or not np.isfinite(yt): err.append(np.nan)
            else: err.append(abs(preds[i] - float(yt)))
        abs_err_arr = np.array(err, dtype=float)
        order_desc = np.argsort(np.nan_to_num(-abs_err_arr, nan=-np.inf))
        finite_idx = [i for i in order_desc if np.isfinite(abs_err_arr[i])]
        top10_idx = finite_idx[:10]

        df = pd.DataFrame({
            "mol_index": top10_idx,
            "SMILES": [smiles_list[i] for i in top10_idx],
            "type": [types_list[i] if types_list else "All" for i in top10_idx],
            "y_true": [y_true[i] for i in top10_idx],
            "y_pred": [preds[i] for i in top10_idx],
            "abs_error": [float(abs_err_arr[i]) for i in top10_idx],
        })
        df.to_csv(dirs["Tables"] / f"top10_errors_{prop_name}.csv", index=False)

    # IG & DLS
    ig_node_attr: List[torch.Tensor] = []
    ig_edge_attr: List[torch.Tensor] = []
    dls_node_attr: List[torch.Tensor] = []

    for g in tqdm(graphs, desc=f"[ATTR] {prop_name}"):
        x, bidx, eidx, eattr = _graph_components(g)

        # Integrated Gradients
        if eattr is not None:
            fwd = PerGraphForward(model, pidx, bidx, eidx, attr_on="both")
            ig = IntegratedGradients(fwd)
            na, ea = ig.attribute(inputs=(x.requires_grad_(True), eattr.requires_grad_(True)),
                                  baselines=(torch.zeros_like(x), torch.zeros_like(eattr)),
                                  n_steps=ig_steps)
            ig_node_attr.append(na.detach().cpu()); ig_edge_attr.append(ea.detach().cpu())
        else:
            fwd = PerGraphForward(model, pidx, bidx, eidx, attr_on="node", fixed_edge_attr=None)
            ig = IntegratedGradients(fwd)
            na = ig.attribute(inputs=x.requires_grad_(True), baselines=torch.zeros_like(x), n_steps=ig_steps)
            ig_node_attr.append(na.detach().cpu())

        # DeepLiftShap (nodes only)
        fwdn = PerGraphForward(model, pidx, bidx, eidx, attr_on="node", fixed_edge_attr=eattr)
        dls = DeepLiftShap(fwdn)
        k = max(2, int(dls_k))
        choose = torch.randint(0, x.size(0), (k,))
        baselines = x[choose, :].detach()
        d_na = dls.attribute(inputs=x.detach().clone().requires_grad_(True), baselines=baselines)
        dls_node_attr.append(d_na.detach().cpu())

    # RDKit visuals (IG highlights) -> SVG
    if RDKit_AVAILABLE:
        rdir = dirs["RDKit"]; rdir.mkdir(parents=True, exist_ok=True)
        for i, (smi, na) in enumerate(zip(smiles_list, ig_node_attr)):
            ea = ig_edge_attr[i] if (len(ig_edge_attr) > 0 and i < len(ig_edge_attr)) else None
            g  = graphs[i] if i < len(graphs) else None
            _rdkit_save_single_svg(smi, na, ea, g, rdir / f"mol_{i:04d}.svg",
                                   top_atoms=top_atoms, top_bonds=top_bonds)

    # Top-4 panel (pure SVG grid using RDKit SVGs)
    if RDKit_AVAILABLE and abs_err_arr is not None:
        order = np.argsort(-np.nan_to_num(abs_err_arr, nan=-np.inf))
        top4_idx = [i for i in order if np.isfinite(abs_err_arr[i])][:4]
        if top4_idx:
            paths = [dirs["RDKit"] / f"mol_{i:04d}.svg" for i in top4_idx]
            titles = []
            for i in top4_idx:
                smi = smiles_list[i]; short = smi if len(smi) <= 48 else smi[:45] + "…"
                typ = types_list[i] if types_list else "All"
                titles.append(f"{typ}\n{short}\n|err|={abs_err_arr[i]:.2f}")
            _svg_panel_from_svgs(paths, titles, dirs["Figures"] / f"top4_panel_{prop_name}.svg")

    # Element-wise (IG + DLS)
    _elementwise(ig_node_attr, smiles_list, types_list if types_list else None,
                 dirs["Tables"], dirs["Figures"], title="IG")
    _elementwise(dls_node_attr, smiles_list, types_list if types_list else None,
                 dirs["Tables"], dirs["Figures"], title="DLS")

    return preds, (abs_err_arr.tolist() if abs_err_arr is not None else None)

# ===== Split + labels =====
def _select_split(surfpro: SurfProDB, split: str):
    split = (split or "test").lower()
    if split.startswith("val"):
        val_obj = getattr(surfpro, "val", None)
        feats = getattr(val_obj, "feats", None)
        df    = getattr(surfpro, "val_df", None) or getattr(surfpro, "validation_df", None)
    elif split.startswith("train"):
        tr_obj = getattr(surfpro, "train", None)
        feats = getattr(tr_obj, "feats", None)
        df    = getattr(surfpro, "train_df", None)
    else:
        te_obj = getattr(surfpro, "test", None)
        feats = getattr(te_obj, "feats", None)
        df    = getattr(surfpro, "test_df", None)
    if feats is None: raise RuntimeError(f"No feats found for split='{split}'.")
    return list(feats), (df if isinstance(df, pd.DataFrame) else None)

def _labels_from_graphs_or_df(graphs: List[Data], df: Optional[pd.DataFrame], propnames: List[str]):
    y_lists: List[List[Optional[float]]] = []
    if df is not None and all(p in df.columns for p in propnames):
        for p in propnames:
            col = pd.to_numeric(df[p], errors="coerce")
            y_lists.append([float(x) if np.isfinite(x) else None for x in col.tolist()])
        return y_lists
    for pidx in range(len(propnames)):
        arr: List[Optional[float]] = []
        for g in graphs:
            y = getattr(g, "y", None)
            if y is None or pidx >= int(y.view(-1).numel()):
                arr.append(None)
            else:
                v = float(y.view(-1)[pidx].item())
                arr.append(v if np.isfinite(v) else None)
        y_lists.append(arr)
    return y_lists

# ===== Main =====
def main():
    # Load params + selected confs
    params_path = Path("./params.yaml").resolve()
    if not params_path.exists(): raise FileNotFoundError(f"params.yaml not found at {params_path}")
    base_cfg = OmegaConf.load(str(params_path))
    cfg = _resolve_selected_cfg(base_cfg, params_path.parent)

    # Working dirs / task
    workdir = Path(str(_maybe_get(cfg, "host.workdir", params_path.parent))).expanduser()
    task = _maybe_get(cfg, "task.name", None) or Path(str(_maybe_get(cfg, "config.select.task", "task/multi.yaml"))).stem
    task_dir = workdir / "out" / task

    # Output dirs from YAML
    outdir = Path(str(_maybe_get(cfg, "analysis.outdir", task_dir / "IG_DLS_Results"))).expanduser()
    figs_dir = outdir / "Figures"
    tabs_dir = outdir / "Tables"
    rdk_dir  = outdir / "RDKit"
    summ_dir = outdir / "Summary"
    for d in (figs_dir, tabs_dir, rdk_dir, summ_dir): d.mkdir(parents=True, exist_ok=True)

    # Data + split
    split = str(_maybe_get(cfg, "analysis.split", "test"))
    surfpro: SurfProDB = _load_pickle_robust(workdir / "data" / task / "surfpro.pkl")
    graphs, df = _select_split(surfpro, split)

    # SMILES + types
    if df is not None:
        smiles_list = df["SMILES"].astype(str).tolist() if "SMILES" in df.columns else [getattr(g, "smiles", "") for g in graphs]
        tcol = _pick_type_col(df); types_list = df[tcol].astype(str).tolist() if tcol else None
    else:
        smiles_list = [getattr(g, "smiles", "") for g in graphs]; types_list = None

    propnames = list(surfpro.propnames)

    # Model
    in_ch = graphs[0].x.size(-1)
    edim  = 0 if getattr(graphs[0], "edge_attr", None) is None else graphs[0].edge_attr.size(-1)
    model = _build_model_from_cfg(cfg, propnames, in_ch, edim)
    ckpt_path = _find_checkpoint(task_dir)
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        sd = state["state_dict"]
        if any(k.startswith("model.") for k in sd.keys()): sd = {k.split("model.",1)[-1]: v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
    else:
        model.load_state_dict(state, strict=False)
    model.eval()

    # Hyperparams
    method = str(_maybe_get(cfg, "analysis.method", "both")).lower()
    ig_steps  = int(_maybe_get(cfg, "analysis.ig.steps", 128))
    dls_k     = int(_maybe_get(cfg, "analysis.dls.k", 8))
    top_atoms = int(_maybe_get(cfg, "analysis.viz.top_atoms", 3))
    top_bonds = int(_maybe_get(cfg, "analysis.viz.top_bonds", 3))
    by_type   = bool(_maybe_get(cfg, "analysis.multi.by_type", True))

    # Labels
    Y_lists = _labels_from_graphs_or_df(graphs, df, propnames)

    # Accumulators
    overall_err_sum = np.zeros(len(graphs), dtype=float)
    summary_metrics: Dict[str, Dict[str, float]] = {}
    any_labels = False

    # Per property
    dirs = {"Figures": figs_dir, "Tables": tabs_dir, "RDKit": rdk_dir}
    for pidx, pname in enumerate(propnames):
        y_true = Y_lists[pidx] if Y_lists and len(Y_lists) > pidx else None
        if y_true and any(v is not None for v in y_true): any_labels = True

        preds, abs_err = _attribute_property(
            model=model, graphs=graphs, pidx=pidx, prop_name=pname,
            y_true=y_true, smiles_list=smiles_list,
            types_list=(types_list if by_type else None),
            dirs=dirs, ig_steps=ig_steps if method in ("both","ig") else 1,
            dls_k=dls_k if method in ("both","dls") else 2,
            top_atoms=top_atoms, top_bonds=top_bonds
        )

        # per-prop metrics again (convenience)
        if y_true is not None: summary_metrics[pname] = _metrics_dict(y_true, preds)
        if abs_err is not None: overall_err_sum += np.nan_to_num(np.asarray(abs_err, dtype=float), nan=0.0)
        print(f"[DONE] {pname}")

    # Summary
    if any_labels:
        order = np.argsort(-overall_err_sum)
        top10_idx = order[:10].tolist()
        df_overall = pd.DataFrame({
            "mol_index": top10_idx,
            "SMILES": [smiles_list[i] for i in top10_idx],
            "type": [types_list[i] if (types_list and i < len(types_list)) else "All" for i in top10_idx],
            "sum_abs_error_across_props": [float(overall_err_sum[i]) for i in top10_idx],
        })
        df_overall.to_csv(summ_dir / "top10_errors_overall_sum_across_props.csv", index=False)
        summary_metrics["overall"] = {"n_molecules": int(len(graphs))}
    (outdir / "metrics_summary.json").write_text(json.dumps(summary_metrics, indent=2))

    print(f"[OK] SVGs in {figs_dir} | RDKit in {rdk_dir} | CSVs in {tabs_dir} | Summary in {summ_dir}")

if __name__ == "__main__":
    main()
