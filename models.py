import json
import os
import time
import zlib

import numpy as np
import torch
import torch.nn as nn

from subsets import random_subset, spread_subset

MODEL_VERSION = 2
MAX_SLOTS = 12
CH_PER_SLOT = 8
LS_CH = 6
IN_CH = MAX_SLOTS * CH_PER_SLOT + LS_CH
LS_CLIP = 10.0  # LS tensor clipping limit in ×1000 units.
ANISO_WEIGHT = 1.0  # Weight of the anisotropy loss.
BETA_NLL = 0.5  # Variance exponent (0 for NLL, 1 for MSE-like gradients).
FLIP_X = np.array([1, -1, 1, -1, 1, 1], np.float32)  # Component signs under x-axis reflection.
CONDITIONS = ["6", "9", "12", "r6", "r9", "r12"]  # Direction counts, with r marking random subsets.
DIAG = (0, 2, 5)
ELEM_W = (1.0, 2.0, 1.0, 2.0, 2.0, 1.0)  # Tensor component multiplicities in a symmetric 3×3 matrix.


# Encode each direction with its log attenuation and sign-invariant gradient features.
def dir_features(g):
    x, y, z = np.asarray(g, np.float32).T
    return np.stack([x * x, 2 * x * y, y * y, 2 * x * z, 2 * y * z, z * z], 1)


def to_slots(signal, bvecs, rng=None):
    """signal has shape (..., n), bvecs has shape (n, 3), and rng controls slot shuffling."""
    n = signal.shape[-1]
    if n > MAX_SLOTS:
        raise ValueError(f"{n} directions; at most {MAX_SLOTS} supported")
    slots = rng.permutation(MAX_SLOTS)[:n] if rng is not None else np.arange(n)
    logsig = np.where(signal > 0, -np.log(np.clip(signal, 1e-3, None)), 0.0)
    sig = np.zeros((MAX_SLOTS,) + signal.shape[:-1], np.float32)
    sig[slots] = np.moveaxis(logsig, -1, 0)
    feats = np.zeros((MAX_SLOTS, 6), np.float32)
    feats[slots] = dir_features(bvecs)
    present = np.zeros(MAX_SLOTS, np.float32)
    present[slots] = 1
    return sig, feats, present


def ls_tensor(sig, feats):
    dev_type = sig.device.type if sig.device.type in ("cuda", "cpu") else "cpu"
    with torch.autocast(dev_type, enabled=False):
        f = feats.float()
        if f.shape[0] > 1 and f.stride(0) == 0:
            pinv = torch.linalg.pinv(f[:1]).expand(f.shape[0], -1, -1)
        else:
            pinv = torch.linalg.pinv(f)
        d = torch.einsum("bks,bs...->bk...", pinv, sig.float())
        return d.clamp(-LS_CLIP, LS_CLIP)


def encode(sig, feats, present):
    B, S = sig.shape[:2]
    sp = sig.shape[2:]
    ones = [1] * len(sp)
    f = feats.view(B, S, 6, *ones).expand(B, S, 6, *sp)
    p = present.view(B, S, 1, *ones).expand(B, S, 1, *sp)
    slots = torch.cat([sig.unsqueeze(2), f, p], 2).reshape(B, S * CH_PER_SLOT, *sp)
    return torch.cat([slots, ls_tensor(sig, feats).to(slots.dtype)], 1)


def _add_ls(out, x):
    ls = x[:, -LS_CH:].float()
    out = out.float()
    return torch.cat([out[:, :6] + ls, out[:, 6:]], 1)


# Both networks predict a correction to the least-squares tensor.
class VoxelMLP(nn.Module):

    def __init__(self, hidden=256, layers=3, out_ch=6):
        super().__init__()
        mods, d = [], IN_CH
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.LeakyReLU(0.1)]
            d = hidden
        head = nn.Linear(d, out_ch)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        mods.append(head)
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return _add_ls(self.net(x), x)


def _block(cin, cout):
    g = min(8, cout)
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1), nn.GroupNorm(g, cout), nn.LeakyReLU(0.1, inplace=True),
        nn.Conv3d(cout, cout, 3, padding=1), nn.GroupNorm(g, cout), nn.LeakyReLU(0.1, inplace=True))


class UNet3D(nn.Module):
    """Patch dimensions must be divisible by 2**depth."""

    def __init__(self, base=16, depth=3, out_ch=12):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.inc = _block(IN_CH, chs[0])
        self.downs = nn.ModuleList(
            [nn.Sequential(nn.MaxPool3d(2), _block(chs[i], chs[i + 1])) for i in range(depth)])
        self.ups = nn.ModuleList(
            [nn.ConvTranspose3d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.decs = nn.ModuleList([_block(chs[i] * 2, chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv3d(chs[0], out_ch, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        h = skips.pop()
        for up, dec in zip(self.ups, self.decs):
            h = dec(torch.cat([up(h), skips.pop()], 1))
        return _add_ls(self.head(h), x)


def build_model(cfg):
    out_ch = 12 if cfg["nll"] else 6
    if cfg["model"] == "mlp":
        return VoxelMLP(cfg.get("hidden", 256), cfg.get("layers", 3), out_ch)
    return UNet3D(cfg.get("base", 16), cfg.get("depth", 3), out_ch)


def split_outputs(out):
    o = out.movedim(1, -1) if out.dim() > 2 else out
    tensor = o[..., :6]
    logvar = o[..., 6:12] if o.shape[-1] == 12 else None
    return tensor, logvar


# Sample brain voxels for the MLP and 3D patches for the U-Net.
class SubjectStore:

    def __init__(self, data_dir):
        self.data_dir = data_dir
        path = os.path.join(data_dir, "subsets.json")
        self.fixed = json.load(open(path)) if os.path.exists(path) else {}
        self.cache = {}

    def get(self, sub):
        if sub not in self.cache:
            d = os.path.join(self.data_dir, sub)
            mask = np.load(os.path.join(d, "mask.npy"))
            self.cache[sub] = dict(
                dwi=np.load(os.path.join(d, "dwi.npy"), mmap_mode="r"),
                gt=np.load(os.path.join(d, "gt_tensor.npy"), mmap_mode="r"),
                mask=mask,
                bvecs=np.load(os.path.join(d, "bvecs.npy")),
                bvals=np.load(os.path.join(d, "bvals.npy")),
                brain=np.argwhere(mask))
        return self.cache[sub]


def choose_dirs(mode, store, sub, rng, n=None):
    bvecs = store.get(sub)["bvecs"]
    if mode == "fixed":
        key = str(n) if n is not None else str(rng.choice([6, 9, 12]))
        return np.array(store.fixed[sub][key])
    n = n if n is not None else int(rng.integers(6, MAX_SLOTS + 1))
    return random_subset(bvecs, n, rng)


def condition_indices(cond, sub, bvecs, fixed):
    if cond.startswith("r"):
        rng = np.random.default_rng(zlib.crc32(f"{sub}-{cond}".encode()))
        return random_subset(bvecs, int(cond[1:]), rng)
    if cond.startswith("low"):
        return spread_subset(bvecs, int(cond[3:]))
    return np.array(fixed[sub][cond])


def rician(sig, sigma, rng):
    if sigma <= 0:
        return sig
    n1 = rng.normal(0, sigma, sig.shape).astype(np.float32)
    n2 = rng.normal(0, sigma, sig.shape).astype(np.float32)
    return np.sqrt((sig + n1) ** 2 + n2 ** 2)


def crop(arr, start, size):
    sl, pads = [], []
    for s, d in zip(start, arr.shape[:3]):
        a, b = max(s, 0), min(s + size, d)
        sl.append(slice(a, b))
        pads.append((a - s, s + size - b))
    out = np.asarray(arr[tuple(sl)])
    return np.pad(out, pads + [(0, 0)] * (arr.ndim - 3))


def sample_cnn_batch(store, subs, cfg, rng, augment=True, n=None):
    P = cfg["patch"]
    sigs, feats, pres, gts, masks = [], [], [], [], []
    for _ in range(cfg["batch"]):
        sub = subs[rng.integers(len(subs))]
        d = store.get(sub)
        idx = choose_dirs(cfg["mode"], store, sub, rng, n)
        c = d["brain"][rng.integers(len(d["brain"]))]
        start = c - P // 2
        sig = crop(d["dwi"], start, P)[..., idx].astype(np.float32)
        gt = crop(d["gt"], start, P).astype(np.float32)
        m = crop(d["mask"], start, P)
        bv = d["bvecs"][idx].astype(np.float32)
        if augment:
            if rng.random() < 0.5:
                sig, gt, m = sig[::-1], gt[::-1] * FLIP_X, m[::-1]
                bv = bv * np.array([-1, 1, 1], np.float32)
            sig = rician(sig, rng.uniform(0, cfg.get("noise_max", 0.03)), rng)
            sig = np.ascontiguousarray(sig) * m[..., None]
            gt, m = np.ascontiguousarray(gt), np.ascontiguousarray(m)
        s, f, p = to_slots(sig, bv, rng if augment and cfg.get("shuffle_slots") else None)
        sigs.append(s); feats.append(f); pres.append(p); gts.append(gt); masks.append(m)
    t = lambda a: torch.from_numpy(np.stack(a))
    return t(sigs), t(feats), t(pres), t(gts), t(masks).float()


def sample_mlp_batch(store, subs, cfg, rng, augment=True, n=None):
    sub = subs[rng.integers(len(subs))]
    d = store.get(sub)
    idx = choose_dirs(cfg["mode"], store, sub, rng, n)
    vox = d["brain"][rng.integers(len(d["brain"]), size=cfg["batch"])]
    vx, vy, vz = vox.T
    sig = np.asarray(d["dwi"][vx, vy, vz])[:, idx].astype(np.float32)
    gt = np.asarray(d["gt"][vx, vy, vz]).astype(np.float32)
    bv = d["bvecs"][idx].astype(np.float32)
    if augment:
        if rng.random() < 0.5:
            gt = gt * FLIP_X
            bv = bv * np.array([-1, 1, 1], np.float32)
        sig = rician(sig, rng.uniform(0, cfg.get("noise_max", 0.03)), rng)
    s, f, p = to_slots(sig, bv, rng if augment and cfg.get("shuffle_slots") else None)
    V = s.shape[1]
    sig_t = torch.from_numpy(np.ascontiguousarray(s.T))
    feats_t = torch.from_numpy(f).unsqueeze(0).expand(V, -1, -1)
    pres_t = torch.from_numpy(p).unsqueeze(0).expand(V, -1)
    return sig_t, feats_t, pres_t, torch.from_numpy(gt), torch.ones(V)


def sample_batch(store, subs, cfg, rng, augment=True, n=None):
    f = sample_mlp_batch if cfg["model"] == "mlp" else sample_cnn_batch
    return f(store, subs, cfg, rng, augment, n)


# Combine masked tensor error with an anisotropy penalty, using beta-NLL during uncertainty training.
def deviatoric(d):
    md = (d[..., 0] + d[..., 2] + d[..., 5]) / 3
    out = d.clone()
    for k in DIAG:
        out[..., k] = out[..., k] - md
    return out


def tensor_mse(pred, gt, mask):
    m = mask.unsqueeze(-1)
    return (((pred - gt) ** 2) * m).sum() / (m.sum() * 6).clamp_min(1)


def masked_loss(pred, logvar, gt, mask, use_nll):
    m = mask.unsqueeze(-1)
    denom = (m.sum() * 6).clamp_min(1)
    err2 = (pred - gt) ** 2
    if use_nll and logvar is not None:
        lv = logvar.clamp(-10, 10)
        main = 0.5 * (lv + err2 * torch.exp(-lv))
        if BETA_NLL > 0:
            main = main * torch.exp(lv).detach() ** BETA_NLL
    else:
        main = err2
    loss = (main * m).sum() / denom
    if ANISO_WEIGHT > 0:
        w = pred.new_tensor(ELEM_W)
        aniso = (deviatoric(pred) - deviatoric(gt)) ** 2 * w
        loss = loss + ANISO_WEIGHT * (aniso * m).sum() / denom
    return loss


def forward_batch(model, batch, device, amp):
    sig, feats, pres, gt, mask = (b.to(device, non_blocking=True) for b in batch)
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        out = model(encode(sig, feats, pres))
    pred, logvar = split_outputs(out.float())
    return pred, logvar, gt, mask


@torch.no_grad()
def validate(model, store, subs, cfg, device, amp):
    model.eval()
    rng = np.random.default_rng(1234)
    vcfg = dict(cfg, mode="fixed" if store.fixed else "random")
    total, count = 0.0, 0
    for sub in subs:
        for n in (6, 12):
            for _ in range(cfg.get("val_batches", 4)):
                pred, _, gt, mask = forward_batch(
                    model, sample_batch(store, [sub], vcfg, rng, augment=False, n=n), device, amp)
                total += tensor_mse(pred, gt, mask).item()
                count += 1
    model.train()
    return total / max(count, 1)


def train(cfg, data_dir, run_dir, device):
    os.makedirs(run_dir, exist_ok=True)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    splits = json.load(open(os.path.join(data_dir, "splits.json")))
    store = SubjectStore(data_dir)
    amp = device.type == "cuda"
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, hist, best = 0, [], float("inf")

    last = os.path.join(run_dir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck.get("model_version", 1) != MODEL_VERSION:
            raise ValueError(f"{last} was written by models.py version {ck.get('model_version', 1)}; "
                             f"this is version {MODEL_VERSION}. Use a fresh run folder.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, hist, best = ck["epoch"] + 1, ck["hist"], ck["best"]
        rng.bit_generator.state = ck["rng"]
        print(f"resuming {cfg['name']} at epoch {start}")

    if start == 0:
        val0 = validate(model, store, splits["val"], cfg, device, amp)
        print(f"{cfg['name']}: untrained (= least squares) val MSE {val0:.4f}")

    for epoch in range(start, cfg["epochs"]):
        t0 = time.time()
        use_nll = cfg["nll"] and epoch >= cfg.get("warmup_epochs", 0)
        model.train()
        losses = []
        for _ in range(cfg["iters"]):
            pred, logvar, gt, mask = forward_batch(
                model, sample_batch(store, splits["train"], cfg, rng), device, amp)
            loss = masked_loss(pred, logvar, gt, mask, use_nll)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        val = validate(model, store, splits["val"], cfg, device, amp)
        hist.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_mse=val,
                         loss_type="nll" if use_nll else "mse", minutes=(time.time() - t0) / 60))
        if val < best:
            best = val
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, hist=hist, best=best,
                        rng=rng.bit_generator.state, model_version=MODEL_VERSION), last)
        json.dump(hist, open(os.path.join(run_dir, "history.json"), "w"), indent=2)
        print(f"{cfg['name']} epoch {epoch + 1}/{cfg['epochs']}: train {hist[-1]['train_loss']:.4f} "
              f"({hist[-1]['loss_type']}), val MSE {val:.4f}, {hist[-1]['minutes']:.1f} min")
    json.dump(dict(best_val_mse=best, model_version=MODEL_VERSION),
              open(os.path.join(run_dir, "done.json"), "w"))
    return hist


def overfit_check(kind, data_dir, sub, device, iters=100, cfg_overrides=None):
    cfg = dict(model=kind, mode="random", nll=False, seed=0, lr=1e-3, patch=32, batch=2, noise_max=0.0)
    if kind == "mlp":
        cfg["batch"] = 2048
    cfg.update(cfg_overrides or {})
    store, rng = SubjectStore(data_dir), np.random.default_rng(0)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    losses = []
    for i in range(iters):
        pred, logvar, gt, mask = forward_batch(model, sample_batch(store, [sub], cfg, rng), device, False)
        loss = masked_loss(pred, logvar, gt, mask, False)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return losses


# Batch masked voxels for the MLP and blend overlapping U-Net patches with Gaussian weights.
def load_run(run_dir, device, which="best"):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    model = build_model(cfg).to(device)
    path = os.path.join(run_dir, f"{which}.pt")
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_volume(model, cfg, signal, bvecs, mask, device, overlap=0.5, mlp_batch=65536):
    """overlap is the shared fraction of adjacent patches, and mlp_batch counts voxels."""
    model.eval()
    amp = device.type == "cuda"
    sig_s, feats, pres = to_slots(signal.astype(np.float32), bvecs)
    shape = mask.shape
    tensor = np.zeros(shape + (6,), np.float32)
    var = np.zeros(shape + (6,), np.float32) if cfg["nll"] else None
    f_t = torch.from_numpy(feats).to(device)
    p_t = torch.from_numpy(pres).to(device)

    if cfg["model"] == "mlp":
        vox = np.argwhere(mask)
        for i in range(0, len(vox), mlp_batch):
            vx, vy, vz = vox[i:i + mlp_batch].T
            s = torch.from_numpy(np.ascontiguousarray(sig_s[:, vx, vy, vz].T)).to(device)
            V = s.shape[0]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(encode(s, f_t.expand(V, -1, -1), p_t.expand(V, -1)))
            t, lv = split_outputs(out.float())
            tensor[vx, vy, vz] = t.cpu().numpy()
            if var is not None:
                var[vx, vy, vz] = torch.exp(lv.clamp(-10, 10)).cpu().numpy()
        return tensor, var

    P = cfg["patch"]
    step = max(1, int(P * (1 - overlap)))
    padded = [max(s, P) for s in shape]
    sig_p = np.zeros((MAX_SLOTS,) + tuple(padded), np.float32)
    sig_p[:, :shape[0], :shape[1], :shape[2]] = sig_s
    mask_p = np.zeros(padded, bool)
    mask_p[:shape[0], :shape[1], :shape[2]] = mask
    acc_t = np.zeros(tuple(padded) + (6,), np.float32)
    acc_v = np.zeros(tuple(padded) + (6,), np.float32)
    acc_w = np.zeros(tuple(padded), np.float32)
    g = np.exp(-0.5 * ((np.arange(P) - (P - 1) / 2) / (P / 4)) ** 2)
    w = np.maximum(g[:, None, None] * g[None, :, None] * g[None, None, :], 1e-3).astype(np.float32)

    def starts(L):
        s = list(range(0, L - P + 1, step))
        return s if s[-1] == L - P else s + [L - P]

    for x0 in starts(padded[0]):
        for y0 in starts(padded[1]):
            for z0 in starts(padded[2]):
                sl = (slice(x0, x0 + P), slice(y0, y0 + P), slice(z0, z0 + P))
                if not mask_p[sl].any():
                    continue
                x = torch.from_numpy(sig_p[(slice(None),) + sl]).unsqueeze(0).to(device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    out = model(encode(x, f_t.unsqueeze(0), p_t.unsqueeze(0)))
                t, lv = split_outputs(out.float())
                acc_t[sl] += t[0].cpu().numpy() * w[..., None]
                if var is not None:
                    acc_v[sl] += torch.exp(lv[0].clamp(-10, 10)).cpu().numpy() * w[..., None]
                acc_w[sl] += w
    acc_w = np.maximum(acc_w, 1e-8)[..., None]
    crop_back = (slice(0, shape[0]), slice(0, shape[1]), slice(0, shape[2]))
    tensor = (acc_t / acc_w)[crop_back] * mask[..., None]
    if var is not None:
        var = (acc_v / acc_w)[crop_back] * mask[..., None]
    return tensor.astype(np.float32), var


def pred_path(preds_dir, method, cond, sub):
    return os.path.join(preds_dir, method, cond, f"{sub}.npz")


def save_pred(path, tensor, var=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = dict(tensor=tensor.astype(np.float16))
    if var is not None:
        arrays["var"] = var.astype(np.float16)
    np.savez_compressed(path, **arrays)


def load_pred(path):
    z = np.load(path)
    var = z["var"].astype(np.float32) if "var" in z.files else None
    return z["tensor"].astype(np.float32), var


def predict_run(run_dir, data_dir, preds_dir, subjects, device, conds=CONDITIONS, overwrite=False):
    model, cfg = load_run(run_dir, device)
    store = SubjectStore(data_dir)
    for sub in subjects:
        d = store.get(sub)
        for cond in conds:
            path = pred_path(preds_dir, cfg["name"], cond, sub)
            if os.path.exists(path) and not overwrite:
                continue
            idx = condition_indices(cond, sub, d["bvecs"], store.fixed)
            signal = np.asarray(d["dwi"][..., idx], np.float32)
            tensor, var = predict_volume(model, cfg, signal, d["bvecs"][idx], d["mask"], device)
            save_pred(path, tensor, var)
        print(f"{cfg['name']}: predicted {sub}")
