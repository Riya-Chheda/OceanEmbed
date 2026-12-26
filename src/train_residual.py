import os, argparse, time
from pathlib import Path
import numpy as np, pandas as pd, torch

from data_nn import load_all, prepare
from model import OceanEmbed

p = argparse.ArgumentParser()
p.add_argument("--train_years", type=int, nargs="+", default=[2017, 2018])
p.add_argument("--val_start", default="2018-11-01")      # last two months of the training years held out for early stopping
p.add_argument("--test_years", type=int, nargs="+", default=[2019])
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--bs", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--crop", type=int, default=64)
p.add_argument("--patience", type=int, default=10)
p.add_argument("--tag", default="m1_residual")
a = p.parse_args()

ROOT = Path(os.environ.get("OE_ROOT", "/content/drive/MyDrive/OceanEmbed"))
ART = ROOT / "artifacts"; ART.mkdir(exist_ok=True, parents=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
torch.manual_seed(0); rng = np.random.default_rng(0)
print("device:", dev)

# ---------------- data ----------------
ds = load_all(ROOT)
D = prepare(ds, a.train_years, a.val_start, a.test_years)
X, Y, M = (torch.from_numpy(D[k]) for k in ("X", "Y", "M"))
ysd, depths = D["ysd"], D["depths"]
tr_idx, va_idx, te_idx = (np.where(D[k])[0] for k in ("tr", "val", "te"))
N, C, H, W = X.shape
print(f"days -> train {len(tr_idx)} | val {len(va_idx)} | test {len(te_idx)} | grid {H}x{W} | channels {C}")
assert len(tr_idx) > 0 and len(te_idx) > 0, "check years vs the data you built"


def masked_mse(pred, y, m):
    return (((pred - y) ** 2) * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def predict(model, idx, bs=16):
    model.eval(); outs = []
    for i in range(0, len(idx), bs):
        xb = X[torch.as_tensor(idx[i:i + bs])].to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            pr, _ = model(xb)
        outs.append(pr.float().cpu())
    return torch.cat(outs)


def eval_loss(model, idx):
    pr = predict(model, idx)
    return float(masked_mse(pr, Y[torch.as_tensor(idx)], M[torch.as_tensor(idx)].float()))


# ---------------- ridge first guess ----------------
def fit_ridge(d, lam=1.0):
    A = torch.zeros(C + 1, C + 1, dtype=torch.float64)
    b = torch.zeros(C + 1, dtype=torch.float64)
    for i in range(0, len(tr_idx), 32):
        j = torch.as_tensor(tr_idx[i:i + 32])
        x = X[j].permute(0, 2, 3, 1)[M[j, d].bool()].double()
        x = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], 1)
        A += x.T @ x
        b += x.T @ Y[j, d][M[j, d].bool()].double()
    return torch.linalg.solve(A + lam * torch.eye(C + 1, dtype=torch.float64), b).float()


W_r = torch.stack([fit_ridge(d) for d in range(Y.shape[1])])
B = torch.empty_like(Y)
for i in range(0, N, 32):
    B[i:i + 32] = torch.einsum("nchw,dc->ndhw", X[i:i + 32].float(), W_r[:, :-1]) + W_r[:, -1][None, :, None, None]
Y = Y - B     # U-Net now learns only the residual
np.save(ART / f"{a.tag}_ridge_w.npy", W_r.numpy())

for d in range(len(depths)):   # sanity check: ridge alone on test
    j = torch.as_tensor(te_idx)
    e = (Y[j, d].numpy() * ysd[d])[M[j, d].bool().numpy()]
    print(f"depth {depths[d]:.0f} | ridge RMSE {np.sqrt(np.mean(e ** 2)):.3f}")


# ---------------- train ----------------
model = OceanEmbed(in_ch=C, n_depths=Y.shape[1]).to(dev)
print("parameters:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
spe = max(1, len(tr_idx) // a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * spe, pct_start=0.1)
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

best, bad, hist = 1e9, 0, []
ckpt = ART / f"{a.tag}.pt"
t0 = time.time()
for ep in range(a.epochs):
    model.train(); perm = rng.permutation(tr_idx); tl = 0.0
    for s in range(spe):
        b = torch.as_tensor(perm[s * a.bs:(s + 1) * a.bs])
        t, l = rng.integers(0, H - a.crop + 1), rng.integers(0, W - a.crop + 1)
        sl = (slice(None), slice(None), slice(t, t + a.crop), slice(l, l + a.crop))
        xb, yb, mb = X[b][sl].to(dev), Y[b][sl].to(dev), M[b][sl].to(dev).float()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            pr, _ = model(xb)
        loss = masked_mse(pr.float(), yb, mb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        tl += float(loss)
    vl = eval_loss(model, va_idx) if len(va_idx) else tl / spe
    hist.append((ep, tl / spe, vl))
    print(f"epoch {ep:3d} | train {tl / spe:.4f} | val {vl:.4f} | {time.time() - t0:.0f}s")
    if vl < best:
        best, bad = vl, 0
        torch.save(dict(state=model.state_dict(), in_ch=C, n_depths=Y.shape[1]), ckpt)
    else:
        bad += 1
        if len(va_idx) and bad >= a.patience:
            print("early stopping"); break

# ---------------- test ----------------
model.load_state_dict(torch.load(ckpt, map_location=dev)["state"])
pr = predict(model, te_idx)
j = torch.as_tensor(te_idx)
pr = pr + B[j]                 # ridge + correction
yt, mt = Y[j] + B[j], M[j].bool()
rows = []
for d in range(len(depths)):
    mm = mt[:, d].numpy()
    pp = (pr[:, d].numpy() * ysd[d])[mm]
    tt = (yt[:, d].numpy() * ysd[d])[mm]
    r0 = float(np.sqrt(np.mean(tt ** 2)))
    r1 = float(np.sqrt(np.mean((pp - tt) ** 2)))
    rows.append(dict(depth=round(float(depths[d])), rmse_B0_clim=r0, rmse_NN=r1,
                     skill_NN=1 - (r1 / r0) ** 2, corr_NN=float(np.corrcoef(pp, tt)[0, 1]),
                     bias_NN=float(np.mean(pp - tt))))
res = pd.DataFrame(rows).round(3)
res.to_csv(ART / f"{a.tag}_test_results.csv", index=False)

base = ROOT / "baseline_results.csv"
if base.exists():
    b = pd.read_csv(base)[["depth", "rmse_B1_ridge", "rmse_B2_hgb", "skill_B1", "skill_B2"]]
    res = res.merge(b, on="depth", how="left")
print(res.to_string(index=False))

# ---------------- save for the app ----------------
np.savez(ART / f"{a.tag}_norm_stats.npz", ysd=ysd, depths=depths, clim_T=D["clim_T"], clim_in=D["clim_in"],
         in_mu=D["in_mu"], in_sd=D["in_sd"], lat=ds.latitude.values, lon=ds.longitude.values)
pd.DataFrame(hist, columns=["epoch", "train", "val"]).to_csv(ART / f"{a.tag}_history.csv", index=False)
print("saved to", ART)