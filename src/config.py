#Config code for easy execution, removal of Hydra and streamline running.
#Define via params.yaml

from __future__ import annotations
from pathlib import Path
from typing import Iterable
from omegaconf import OmegaConf, DictConfig

REQUIRED_BASE: list[str] = [
    "host.workdir",
    "task.name",
    "task.n_splits",
    "task.scale",
]

def _root() -> Path:
    return Path(__file__).resolve().parents[1]  # project root

def _load_yaml(p: Path) -> DictConfig:
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    return OmegaConf.load(str(p))

def _select(cfg: DictConfig, dotted: str, default=None):
    v = OmegaConf.select(cfg, dotted)
    return default if v is None else v

def _missing(cfg: DictConfig, keys: Iterable[str]) -> list[str]:
    return [k for k in keys if OmegaConf.select(cfg, k) is None]

# ----------------------------- Mappers -----------------------------

def _map_task_block(task_flat: DictConfig) -> DictConfig:
    t = {
        "task": {
            "name": _select(task_flat, "name"),
            "n_splits": int(_select(task_flat, "n_splits", 1)),
            "scale": bool(_select(task_flat, "scale", True)),
            # pass-throughs if present (harmless if unused)
            "props": _select(task_flat, "props"),
            "units": _select(task_flat, "units"),
            "data_seed": _select(task_flat, "data_seed"),
        }
    }
    return OmegaConf.create(t)

def _map_model_block(model_flat: DictConfig) -> DictConfig:
    h = _select(model_flat, "hidden_channels")
    o = _select(model_flat, "out_channels")
    m = {
        "model": {
            "name": _select(model_flat, "name"),
            "class": _select(model_flat, "class"),
            "kind": _select(model_flat, "kind"),         # : shared/partial/separate
            "featurize": _select(model_flat, "featurize", "graph"),

            "hidden_channels": h,
            "hidden_dim": h,
            "out_channels": o,
            "out_dim": o,

            "num_layers": _select(model_flat, "num_layers", 2),
            "num_timesteps": _select(model_flat, "num_timesteps", 2),
            "dropout": _select(model_flat, "dropout", 0.0),
            "seed": _select(model_flat, "seed"),
            "learning_rate": _select(model_flat, "learning_rate"),

            # partially-shared model extras (ignored by shared/separate)
            "adapter_bottleneck": _select(model_flat, "adapter_bottleneck"),
            "adapter_dropout": _select(model_flat, "adapter_dropout"),
        }
    }

    if _select(model_flat, "n_epochs") is not None:
        m["train"] = {"max_epochs": int(model_flat.n_epochs)}
    if _select(model_flat, "n_batch") is not None:
        m.setdefault("dataloader", {})
        m["dataloader"]["batch_size"] = int(model_flat.n_batch)

    return OmegaConf.create(m)

# ----------------------------- Composer -----------------------------

def load_cfg(params_path: str | Path | None = None) -> DictConfig:
    root = _root()
    params_path = Path(params_path) if params_path else (root / "params.yaml")
    base = _load_yaml(params_path)

    # Resolve conf_root against project root if relative
    conf_root = Path(str(_select(base, "config.conf_root", root / "conf"))).expanduser()
    if not conf_root.is_absolute():
        conf_root = (root / conf_root).resolve()

    # Load selected fragments (task/model/host)
    sel = _select(base, "config.select")
    if sel is None:
        raise ValueError("params.yaml missing 'config.select' block.")

    # Task (flat or nested under 'task')
    task_flat = _load_yaml(conf_root / sel["task"])
    task_block = task_flat.task if "task" in task_flat else task_flat
    cfg = OmegaConf.merge(cfg, _map_task_block(task_block))

    # Model (flat or nested under 'model')
    model_flat = _load_yaml(conf_root / sel["model"])
    model_block = model_flat.model if "model" in model_flat else model_flat
    cfg = OmegaConf.merge(cfg, _map_model_block(model_block))

    # ---------------- Validation ----------------
    miss = _missing(cfg, REQUIRED_BASE)
    if miss:
        bullet = "\n  - ".join(miss)
        raise ValueError(f"Composed config missing keys:\n  - {bullet}")

    have_class = OmegaConf.select(cfg, "model.class") is not None
    have_kind = OmegaConf.select(cfg, "model.kind") is not None
    have_feat = OmegaConf.select(cfg, "model.featurize") is not None
    if not (have_class or have_kind or have_feat):
        raise ValueError("Composed config must provide model.class or model.kind (or at least model.featurize).")

    return cfg
