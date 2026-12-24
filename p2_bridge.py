"""Use a matching archive for clean inputs or run the checkpoint on the supplied signal."""
from pathlib import Path
import importlib.util
import json
import re
import zlib

import numpy as np


class PredictionUnavailable(Exception):
    """The requested prediction is unavailable for this run."""


_RUN = re.compile(r"(mlp_fixed|mlp_random|cnn_fixed|cnn_random)_s(0|[1-9]\d*)")


def p2_random_indices(subject, full_bvecs, n):
    from subsets import random_subset

    rng = np.random.default_rng(zlib.crc32(f"{subject}-r{n}".encode()))
    return random_subset(full_bvecs, n, rng)


def _indices(values, n, size, context):
    idx = np.asarray(values)
    if (idx.shape != (n,) or idx.dtype.kind not in "iu" or
            np.any(idx < 0) or np.any(idx >= size) or np.unique(idx).size != n):
        raise ValueError(f"{context}: expected {n} distinct integer indices within 0..{size-1}")
    return idx


def _volume(name, arr, shape, context):
    if arr.shape != shape or arr.dtype.kind != "f" or arr.dtype.itemsize not in (2, 4, 8):
        raise ValueError(f"{context}: {name} must be floating-point with shape {shape}, got {arr.shape}, {arr.dtype}")
    return np.asarray(arr, dtype=np.float32)


def _map_uncertainty(tensor, variance, mask):
    """Propagate independent component variances to FA and MD using first-order derivatives."""
    from tensor_utils import tensor_maps

    fa_sd = np.full(mask.shape, np.nan, dtype=np.float32)
    md_sd = np.full_like(fa_sd, np.nan)
    locations = np.flatnonzero(mask)
    for start in range(0, len(locations), 50_000):
        ids = locations[start:start + 50_000]
        coords = np.unravel_index(ids, mask.shape)
        d, v = tensor[coords], variance[coords]
        ok = np.isfinite(d).all(-1) & np.isfinite(v).all(-1)
        d, v = d[ok], v[ok]
        if not len(d):
            continue
        if np.any(v < 0):
            raise ValueError("P2 component variance is negative inside the calibration mask")
        fa_var = np.zeros(len(d), np.float64)
        step = 1e-3
        for component in range(6):
            shift = np.zeros(6, dtype=np.float32)
            shift[component] = step
            grad = (tensor_maps(d + shift)[0] - tensor_maps(d - shift)[0]) / (2 * step)
            fa_var += np.square(grad.astype(np.float64)) * v[:, component]
        fa_sd.flat[ids[ok]] = np.sqrt(fa_var)
        md_sd.flat[ids[ok]] = np.sqrt(v[:, [0, 2, 5]].astype(np.float64).sum(-1)) / 3
    return {"fa_std": fa_sd, "md_std": md_sd}


class ProjectBridge:
    def __init__(self, project, *, preds_dir=None, runs_dir=None, models_path=None, device=None):
        root = Path(project)
        self.preds_dir = Path(preds_dir) if preds_dir is not None else root / "preds"
        self.runs_dir = Path(runs_dir) if runs_dir is not None else root / "runs"
        self.models_path = Path(models_path) if models_path is not None else root / "models.py"
        self.device = device
        manifest = self.preds_dir / "subsets.json"
        self.export_fixed = json.loads(manifest.read_text()) if manifest.is_file() else {}
        runs = set()
        self._complete = set()
        for folder in self.preds_dir.glob("*"):
            if _RUN.fullmatch(folder.name) and any(folder.glob("*/*.npz")):
                runs.add(folder.name)
        for folder in self.runs_dir.glob("*"):
            if _RUN.fullmatch(folder.name) and all((folder / name).is_file()
                    for name in ("done.json", "config.json", "best.pt")):
                runs.add(folder.name)
                self._complete.add(folder.name)
        self.methods = {}
        for run in sorted(runs):
            method, seed = _RUN.fullmatch(run).groups()
            self.methods.setdefault(method, []).append(int(seed))
        for seeds in self.methods.values():
            seeds.sort()
        self._models = None
        self._checkpoints = {}

    def _read_archive(self, path, subject, indices, full_bvecs, subset_kind, shape, with_std):
        n = len(indices)
        if not path.is_file():
            raise PredictionUnavailable(f"No clean P2 export at {path}")
        with np.load(path, allow_pickle=False) as data:
            if "indices" in data:
                expected = data["indices"]
            elif subset_kind == "random":
                expected = p2_random_indices(subject, full_bvecs, n)
            else:
                expected = self.export_fixed.get(subject, {}).get(str(n))
                if expected is None:
                    raise PredictionUnavailable(
                        f"{path}: deliver P2's subsets.json in {self.preds_dir} or embed indices in this NPZ"
                    )
            expected = _indices(expected, n, len(full_bvecs), str(path))
            if not np.array_equal(expected, indices):
                raise PredictionUnavailable(f"{path}: direction indices differ from the requested set/order")
            if "tensor" not in data:
                raise ValueError(f"{path}: missing tensor")
            tensor = _volume("tensor", data["tensor"], shape, path)
            var = _volume("var", data["var"], shape, path) if with_std and "var" in data else None
        return tensor, var

    def _live(self, run, signal, bvecs, mask):
        if not self.models_path.is_file():
            raise PredictionUnavailable(f"Place P2's models.py at {self.models_path} for checkpoint inference")
        try:
            import torch
        except ModuleNotFoundError as err:
            if err.name != "torch":
                raise
            raise PredictionUnavailable("Checkpoint inference requires a Python environment with PyTorch") from err
        if self._models is None:
            spec = importlib.util.spec_from_file_location("_p2_native_models", self.models_path)
            self._models = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self._models)
        device = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if run not in self._checkpoints:
            folder = self.runs_dir / run
            cfg = json.loads((folder / "config.json").read_text())
            if cfg.get("name") != run or f"{cfg['model']}_{cfg['mode']}_s{cfg['seed']}" != run:
                raise ValueError(f"{folder}: config.json does not match the run directory")
            model = self._models.build_model(cfg).to(device)
            state = torch.load(folder / "best.pt", map_location=device, weights_only=True)
            model.load_state_dict(state["model"] if "model" in state else state)
            model.eval()
            self._checkpoints[run] = model, cfg
        model, cfg = self._checkpoints[run]
        with torch.inference_mode():
            return self._models.predict_volume(model, cfg, signal, bvecs, mask, device)

    def predict(self, method, seed, *, subject, indices, full_bvecs, signal, mask,
                condition="clean", subset_kind="fixed", subset_seed=-1, with_std=False, std_mask=None):
        """indices gives the ordered directions in signal, and subset_seed labels the evaluation draw."""
        run = f"{method}_s{seed}"
        if seed not in self.methods.get(method, ()) or Path(subject).name != subject or not subject:
            raise PredictionUnavailable(f"Unknown run or subject: {run}, {subject}")
        full_bvecs = np.asarray(full_bvecs)
        mask = np.asarray(mask)
        signal = np.asarray(signal)
        if full_bvecs.ndim != 2 or full_bvecs.shape[1] != 3 or mask.ndim != 3 or mask.dtype != np.bool_:
            raise ValueError("Expected a direction table of shape (N, 3) and a 3D boolean mask")
        if signal.ndim != 4 or signal.shape[:-1] != mask.shape or not 1 <= signal.shape[-1] <= 12:
            raise ValueError(f"Input must be a normalized signal volume with 1–12 directions for {mask.shape}")
        n = signal.shape[-1]
        idx = _indices(indices, n, len(full_bvecs), "P3 inputs")
        shape = mask.shape + (6,)
        reason = f"{run}: {condition} requires a fresh checkpoint prediction"
        if condition == "clean" and subset_kind in ("fixed", "random"):
            code = str(n) if subset_kind == "fixed" else f"r{n}"
            path = self.preds_dir / run / code / f"{subject}.npz"
            try:
                tensor, var = self._read_archive(path, subject, idx, full_bvecs, subset_kind, shape, with_std)
            except PredictionUnavailable as err:
                reason = str(err)
            else:
                return self._result(tensor, var, mask, std_mask, "npz")
        if run not in self._complete:
            raise PredictionUnavailable(reason + f"; no completed checkpoint at {self.runs_dir / run}")
        tensor, var = self._live(run, signal, full_bvecs[idx], mask)
        tensor = _volume("tensor", tensor, shape, run)
        var = _volume("var", var, shape, run) if with_std and var is not None else None
        return self._result(tensor, var, mask, std_mask, "checkpoint")

    @staticmethod
    def _result(tensor, var, mask, std_mask, source):
        result = {"tensor": tensor, "source": source}
        if var is not None:
            if std_mask is None:
                std_mask = mask
            elif std_mask.dtype != np.bool_ or std_mask.shape != mask.shape or np.any(std_mask & ~mask):
                raise ValueError("std_mask must be a boolean subset of the brain mask")
            result.update(_map_uncertainty(tensor, var, std_mask))
        return result
