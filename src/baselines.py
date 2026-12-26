import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from data_nn import load_all, prepare

ROOT = Path(os.environ.get("OE_ROOT", "/content/drive/MyDrive/OceanEmbed"))
TRAIN_YEARS = [int(y) for y in os.environ.get("OE_TRAIN", "2017,2018").split(",")]
TEST_YEARS = [int(y) for y in os.environ.get("OE_TEST", "2019").split(",")]
VAL_START = os.environ.get("OE_VAL_START", "2018-11-01")

ds = load_all(ROOT)
D = prepare(ds, TRAIN_YEARS, VAL_START, TEST_YEARS)
X, Y, M = D["X"], D["Y"], D["M"]
ysd, depths = D["ysd"], D["depths"]
feats = np.moveaxis(X[:, :6], 1, -1)          # (N,H,W,6): 4 input anomalies + sin + cos of day of year
print("train days:", int(D["tr"].sum()), "| test days:", int(D["te"].sum()))

rng = np.random.default_rng(0)
rows = []
for d in range(len(depths)):
    m = M[:, d]
    mtr = m & D["tr"][:, None, None]
    mte = m & D["te"][:, None, None]
    Xtr, ytr = feats[mtr], Y[:, d][mtr]
    if len(ytr) > 300_000:
        i = rng.choice(len(ytr), 300_000, replace=False)
        Xtr, ytr = Xtr[i], ytr[i]
    Xte, yte = feats[mte], Y[:, d][mte] * ysd[d]            # back to degrees C

    ridge = Ridge(alpha=1.0).fit(Xtr, ytr)
    hgb = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, random_state=0).fit(Xtr, ytr)
    p1, p2 = ridge.predict(Xte) * ysd[d], hgb.predict(Xte) * ysd[d]

    r0 = float(np.sqrt(np.mean(yte ** 2)))                   # climatology = predict zero anomaly
    r1 = float(np.sqrt(np.mean((p1 - yte) ** 2)))
    r2 = float(np.sqrt(np.mean((p2 - yte) ** 2)))
    rows.append(dict(depth=round(float(depths[d])), rmse_B0_clim=r0, rmse_B1_ridge=r1, rmse_B2_hgb=r2,
                     skill_B1=1 - (r1 / r0) ** 2, skill_B2=1 - (r2 / r0) ** 2,
                     corr_B2=float(np.corrcoef(p2, yte)[0, 1]), bias_B2=float(np.mean(p2 - yte))))
    print("done depth", rows[-1]["depth"])

res = pd.DataFrame(rows).round(3)
print(res.to_string(index=False))
res.to_csv(ROOT / "baseline_results.csv", index=False)