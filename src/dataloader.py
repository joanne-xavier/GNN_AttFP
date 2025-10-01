
#----Adapted Dataloader Script -----#
# Orgiginal Code from SurfPro Directory: https://github.com/BigChemistry-RobotLab/SurfPro/

#Main Changes:  Preserves NaNs; provides boolean masks; robust scaling for multi-output
#Deterministic folds if missing (seed=42)

##### --- Stdlib ---####
import os, sys
from pathlib import Path
from typing import List, Optional, Dict, Any
from copy import deepcopy

####--- Project root ---####
PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

#### --- Third-party ---####
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import RobustScaler
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from torch_geometric.data import Data, Batch

#### --- Local ---####
from src.featurizer import RDKitGraphFeaturizer

PROPS_ALL = ["pCMC", "AW_ST_CMC", "Gamma_max", "Area_min", "Pi_CMC", "pC20"]

#### ---------------------------- Utilities ----------------------------####
def _ensure_out_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

def _explicit_bitvect_to_array(bv) -> np.ndarray:
    arr = np.zeros((1, bv.GetNumBits()), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bv, arr[0])
    return arr[0]

def _normalise_type_col(df: pd.DataFrame) -> pd.DataFrame:
    if "type" in df.columns:
        return df
    if "Surfactant_Type" in df.columns:
        out = df.copy()
        out["type"] = out["Surfactant_Type"]
        return out
    out = df.copy()
    out["type"] = "NA"
    return out

def _load_train(workdir: str) -> pd.DataFrame:
    p = Path(workdir) / "data" / "surfpro_train.csv"
    if not p.exists():
        raise FileNotFoundError("surfpro_train.csv not found under data/")
    return pd.read_csv(p)

def _load_test(workdir: str) -> pd.DataFrame:
    p = Path(workdir) / "data" / "surfpro_test.csv"
    if not p.exists():
        raise FileNotFoundError("surfpro_test.csv not found under data/")
    return pd.read_csv(p)

#### ---------------------------- DataSplit ----------------------------####
class DataSplit(Dataset):
    def __init__(
        self,
        smiles: List[str],
        labels: np.ndarray,
        types: List[str],
        propnames: List[str],
        featurize: str = "graph",
        rdkit_fp_size: int = 2048,
        ecfp_radius: int = 2,
        bidirectional: bool = True,
        self_loop: bool = True,
    ):
        self.smiles = list(smiles)
        self.types = list(types)
        self.propnames = list(propnames)
        self.n_prop = len(self.propnames)
        self.featurize = featurize.lower()

        labels = np.asarray(labels, dtype=float)
        if labels.ndim == 1:
            labels = labels.reshape(-1, 1)
        assert labels.shape[1] == self.n_prop, "labels second dim != n_prop"
        self.labels = torch.tensor(labels, dtype=torch.float32)

        masks = np.where(np.isfinite(labels), 1, 0).astype(np.int8)
        self.masks = torch.tensor(masks, dtype=torch.int8)

        if self.featurize == "graph":
            featurizer = RDKitGraphFeaturizer(bidirectional=bidirectional, self_loop=self_loop)
            self.feats = featurizer(self.smiles)
            if not (isinstance(self.feats, list) and all(isinstance(d, Data) for d in self.feats)):
                raise RuntimeError("RDKitGraphFeaturizer must return list[torch_geometric.data.Data].")
            x0: torch.Tensor = self.feats[0].x
            e0: Optional[torch.Tensor] = getattr(self.feats[0], "edge_attr", None)
            self.in_channels = int(x0.size(-1))
            self.edge_dim = int(e0.size(-1)) if e0 is not None else 0
        elif self.featurize == "rdkit":
            fps = [AllChem.RDKFingerprint(Chem.MolFromSmiles(s)) for s in self.smiles]
            arrs = [_explicit_bitvect_to_array(fp) for fp in fps]
            feats_np = np.stack(arrs, axis=0).astype(np.float32)
            self.feats = torch.from_numpy(feats_np)
            self.in_channels = int(self.feats.shape[1]); self.edge_dim = 0
        elif self.featurize == "ecfp":
            gen = rdFingerprintGenerator.GetMorganGenerator(fpSize=rdkit_fp_size, radius=ecfp_radius)
            fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in self.smiles]
            arrs = [_explicit_bitvect_to_array(fp) for fp in fps]
            feats_np = np.stack(arrs, axis=0).astype(np.float32)
            self.feats = torch.from_numpy(feats_np)
            self.in_channels = int(self.feats.shape[1]); self.edge_dim = 0
        else:
            raise ValueError(f"Unknown featurize={self.featurize}")

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "feats": self.feats[idx],
            "labels": self.labels[idx],
            "masks": self.masks[idx],
            "smiles": self.smiles[idx],
            "types": self.types[idx],
        }

    def collate(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        smiles = [m["smiles"] for m in batch]
        types  = [m["types"]  for m in batch]
        feats_list = [m["feats"] for m in batch]
        feats = Batch.from_data_list(feats_list) if self.featurize == "graph" else torch.stack(feats_list, 0)
        masks  = torch.stack([m["masks"]  for m in batch], 0)
        labels = torch.stack([m["labels"] for m in batch], 0)
        return {"feats": feats, "labels": labels, "masks": masks, "smiles": smiles, "types": types}

    def loader(
        self,
        batch_size=64,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
    ) -> DataLoader:
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            collate_fn=self.collate,
        )

####---------------------------- SurfProDB ----------------------------####
class SurfProDB(Dataset):
    def __init__(
        self,
        task: str = "multi",          # ["all","multi","cmc","awst","gamma","pc20"]
        workdir: str = ".",
        featurize: str = "graph",     # {"graph","rdkit","ecfp"}
        n_folds: int = 5,
        scaled: Optional[bool] = None,
        rdkit_fp_size: int = 2048,
        ecfp_radius: int = 2,
        bidirectional: bool = True,
        self_loop: bool = True,
    ):
        self.task = task
        self.workdir = workdir
        self.featurize = featurize.lower()
        self.n_folds = int(n_folds)
        self.scaled = bool(scaled) if scaled is not None else (task in ["all", "multi"])

        self.in_channels: Optional[int] = None
        self.edge_dim: Optional[int] = None
        self.n_prop: Optional[int] = None
        self.propnames: Optional[List[str]] = None

        self.scaler: Optional[RobustScaler] = None
        self.y_mean: Optional[np.ndarray] = None
        self.y_std: Optional[np.ndarray] = None

        ### ----- Load files (train + test only) -----###
        trn  = _normalise_type_col(_load_train(workdir))
        test = _normalise_type_col(_load_test(workdir))

        #### unit transform on Gamma_max (scaling)-real and scaled units considered
        for df in (trn, test):
            if isinstance(df, pd.DataFrame) and "Gamma_max" in df.columns:
                df.loc[:, "Gamma_max"] = df.loc[:, "Gamma_max"] * 1e6

        self.train_df = deepcopy(self._make_task(trn))
        self.test_df  = deepcopy(self._make_task(test))

        if self.scaled and len(self.propnames) > 1:
            print("[SurfProDB] Scaling ENABLED for multi-property prediction task")
            self._make_scaler(self.train_df)
            trn.loc[:, self.propnames]  = self._scale(trn.loc[:, self.propnames])
            test.loc[:, self.propnames] = self._scale(test.loc[:, self.propnames])

        if "fold" not in trn.columns:
            n = len(trn)
            if n == 0:
                raise ValueError("train has 0 rows — cannot create folds.")
            rng = np.random.RandomState(42)
            perm = rng.permutation(n)
            fold_ids = np.arange(self.n_folds).repeat(int(np.ceil(n / self.n_folds)))[:n]
            fold_series = pd.Series(index=np.arange(n), data=-1, dtype=int)
            fold_series.iloc[perm] = fold_ids
            trn = trn.copy()
            trn["fold"] = fold_series.values

        self.train, self.valid = [], []
        self.test = self._make_datasplit(self._make_task(test),
                                         rdkit_fp_size, ecfp_radius, bidirectional, self_loop)
        for fold in range(self.n_folds):
            tr_idx = np.where(trn.fold != fold)[0]
            va_idx = np.where(trn.fold == fold)[0]
            tr_split = self._make_datasplit(self._make_task(trn.iloc[tr_idx, :]),
                                            rdkit_fp_size, ecfp_radius, bidirectional, self_loop)
            va_split = self._make_datasplit(self._make_task(trn.iloc[va_idx, :]),
                                            rdkit_fp_size, ecfp_radius, bidirectional, self_loop)
            self.train.append(tr_split)
            self.valid.append(va_split)
            if self.in_channels is None: self.in_channels = tr_split.in_channels
            if self.edge_dim    is None: self.edge_dim    = tr_split.edge_dim

        if self.in_channels is None: self.in_channels = self.test.in_channels
        if self.edge_dim    is None: self.edge_dim    = self.test.edge_dim

    ####----- task helpers -----####
    def _make_task(self, df: Optional[pd.DataFrame]) -> pd.DataFrame:
        if df is None:
            return pd.DataFrame(columns=["SMILES","type"] + PROPS_ALL)

        task = (self.task or "multi").lower()
        if task in ["all", None]:
            propnames = PROPS_ALL
        elif task in ["multi"]:
            propnames = ["pCMC", "AW_ST_CMC", "Gamma_max"]
        elif task in ["cmc","pcmc","cmc_only","pcmconly","pcmc_only","pcmc-only","pCMC"]:
            propnames = ["pCMC"]
        elif task in ["awst","aw_st_cmc","AW_ST_CMC"]:
            propnames = ["AW_ST_CMC"]
        elif task in ["gamma","gamma_max","Gamma_max"]:
            propnames = ["Gamma_max"]
        elif task in ["pc20","pC20","PC20"]:
            propnames = ["pC20"]
        else:
            raise ValueError(f"Unknown task: {self.task}")

        cols = ["SMILES","type"] + propnames
        out = df.loc[:, [c for c in cols if c in df.columns]].copy()

        # If single-property: drop rows where that property is NaN
        if len(propnames) == 1 and propnames[0] in out.columns:
            out = out.loc[pd.notna(out[propnames[0]])].reset_index(drop=True)

        self.propnames = propnames
        self.n_prop = len(propnames)

        for c in (["SMILES","type"] + propnames):
            if c not in out.columns:
                out[c] = (np.nan if c in propnames else "NA")

        return out.reset_index(drop=True)

    def _make_datasplit(self, df: pd.DataFrame, rdkit_fp_size: int, ecfp_radius: int,
                        bidirectional: bool, self_loop: bool) -> DataSplit:
        return DataSplit(
            smiles=df.SMILES.tolist(),
            labels=df.loc[:, self.propnames].to_numpy(),
            types=df.type.tolist(),
            propnames=self.propnames,
            featurize=self.featurize,
            rdkit_fp_size=rdkit_fp_size,
            ecfp_radius=ecfp_radius,
            bidirectional=bidirectional,
            self_loop=self_loop,
        )

    #### ----- scaling helpers -----####
    def _make_scaler(self, df: pd.DataFrame):
        arr = np.array(df.loc[:, self.propnames], dtype=float)
        self.scaler = RobustScaler().fit(arr)
        self.y_mean = getattr(self.scaler, "center_", None)
        self.y_std  = getattr(self.scaler, "scale_",  None)

    def _scale(self, y):
        y_arr = np.asarray(y, dtype=float)
        if self.scaler is not None:
            return self.scaler.transform(y_arr)
        if self.y_mean is not None and self.y_std is not None:
            return (y_arr - np.asarray(self.y_mean)) / (np.asarray(self.y_std) + 1e-8)
        return y_arr

    def unscale(self, yhat):
        yhat_arr = np.asarray(yhat, dtype=float)
        if self.scaler is not None:
            return self.scaler.inverse_transform(yhat_arr)
        if self.y_mean is not None and self.y_std is not None:
            return yhat_arr * np.asarray(self.y_std) + np.asarray(self.y_mean)
        return yhat_arr

if __name__ == "__main__":
    import pickle
    from src.config import load_cfg

    cfg = load_cfg(PROJECT_ROOT / "params.yaml")
    surfpro = SurfProDB(
        task=cfg.task.name,
        workdir=cfg.host.workdir,
        featurize=getattr(cfg.model, "featurize", "graph"),
        n_folds=getattr(cfg.task, "n_splits", 5),
        scaled=getattr(cfg.task, "scale", None),
        rdkit_fp_size=getattr(cfg.model, "fp_size", 2048),
        ecfp_radius=getattr(cfg.model, "ecfp_radius", 2),
        bidirectional=getattr(cfg.model, "bidirectional", True),
        self_loop=getattr(cfg.model, "self_loop", True),
    )

    out_dir = _ensure_out_dir(Path(f"{cfg.host.workdir}/data/{cfg.task.name}"))
    with open(out_dir / "surfpro.pkl", "wb") as f:
        pickle.dump(surfpro, f)

    parts = [p for p in (surfpro.train_df, surfpro.test_df) if isinstance(p, pd.DataFrame) and not p.empty]
    if parts:
        raw_df = (pd.concat(parts, ignore_index=True, sort=False)
                    .sort_values(["SMILES"], na_position="last")
                    .drop_duplicates(subset=["SMILES"], keep="first")
                    .reset_index(drop=True))
        ordered_cols = ["SMILES", "type"] + surfpro.propnames
        raw_df = raw_df[[c for c in ordered_cols if c in raw_df.columns]]
        raw_df.to_csv(out_dir / "df_raw.csv", index=False)
        print(f"[INFO] df_raw.csv written with {len(raw_df)} unique SMILES (props={surfpro.propnames})")

    dims = {
        "in_channels": surfpro.in_channels,
        "edge_dim":    surfpro.edge_dim,
        "n_prop":      surfpro.n_prop,
        "propnames":   surfpro.propnames,
        "featurize":   surfpro.featurize,
    }
    pd.Series(dims, dtype="object").to_json(out_dir / "feature_dims.json")
    print(f"[INFO] Feature dims: {dims}")
