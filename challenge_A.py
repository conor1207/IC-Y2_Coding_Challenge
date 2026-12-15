"""Challenge A - Velocita Racing tyre compounds.

Run:  python challenge_A.py [path/to/velocita_tyre_compounds.xlsx]
Only sheets blends, track_tests, candidates are read (the workbook also holds a
hidden sheet `_analysis_notes`; it is deliberately NOT used - see CLEANING LOG).
Outputs: printed report + candidates_A_predictions.csv + figures in ./figs_A
"""
import sys, os, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GroupKFold, cross_val_predict, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, roc_auc_score, accuracy_score, f1_score

RNG = 0
PATH = sys.argv[1] if len(sys.argv) > 1 else "velocita_tyre_compounds.xlsx"
W = ["w_SBR23", "w_SBR40", "w_BR", "w_NR", "w_resin", "w_oil"]
K0 = 273.15
os.makedirs("figs_A", exist_ok=True)
log = []
def note(msg):
    log.append(msg); print("[clean]", msg)

# ---------------------------------------------------------------- 1. LOAD + CLEAN
raw = pd.read_excel(PATH, sheet_name=["blends", "track_tests", "candidates"], dtype=object)
blends, tests, cands = (raw[k].copy() for k in ("blends", "track_tests", "candidates"))

SENTINELS = ["-", "missing", "?", "n/a", "na", "nan", ""]
def to_num(s, sentinel_vals=()):
    """text -> float: decimal commas, '~' prefixes, text missing markers, numeric sentinels."""
    s = s.astype(str).str.strip().str.replace(",", ".", regex=False).str.lstrip("~")
    s = s.where(~s.str.lower().isin(SENTINELS))
    x = pd.to_numeric(s, errors="coerce")
    for v in sentinel_vals:
        x = x.mask(np.isclose(x, v))
    return x

def clean_recipe_table(d):
    d = d.copy()
    for c in W + ["filler_phr", "cure_time_min", "mixer_temp_C"]:
        d[c] = to_num(d[c], sentinel_vals=(-999, 999))
    # --- composition errors
    neg = (d[W] < 0).any(axis=1)
    d.loc[neg, W] = d.loc[neg, W].mask(d.loc[neg, W] < 0)     # -0.05 placeholder -> missing
    big = d[W].sum(axis=1, skipna=True) > 1.5                 # one component 10x too large
    for i in d.index[big]:
        j = d.loc[i, W].idxmax(); d.loc[i, j] /= 10
    n_miss = d[W].isna().sum(axis=1)
    for i in d.index[n_miss == 1]:                             # one gap -> closure to 1
        j = d.loc[i, W].index[d.loc[i, W].isna()][0]
        d.loc[i, j] = max(1 - d.loc[i, W].sum(skipna=True), 0)
    d[W] = d[W].div(d[W].sum(axis=1), axis=0)                  # tiny rounding drift
    note(f"{int(neg.sum())} rows with negative fraction (-0.05 placeholder) -> recomputed by closure; "
         f"{int(big.sum())} rows with a fraction ~10x too large -> divided by 10; fractions renormalised to sum 1")
    return d

blends = clean_recipe_table(blends)
cands = clean_recipe_table(cands)
blends["Tg"] = to_num(blends["Tg_measured_C"])
K = blends["Tg"] > 150
blends.loc[K, "Tg"] -= K0
note(f"{int(K.sum())} Tg values >150 are Kelvin (Tg-dsc_onset offset only makes sense in degC) -> converted to degC")
blends["blend_id"] = blends["blend_id"].astype(str).str.strip()

# duplicates: exact repeats and re-measured repeats -> one row per blend_id (mean Tg)
n0 = len(blends)
agg = {c: "first" for c in W + ["filler_phr", "cure_time_min", "mixer_temp_C"]}
agg["Tg"] = "mean"
blends = blends.groupby("blend_id", as_index=False).agg(agg)
note(f"{n0 - len(blends)} duplicate blend_id rows merged (replicate Tg averaged) -> {len(blends)} blends")

# ---- columns deliberately NOT used as inputs
note("dropped: operator, date_mixed (irrelevant), mixer_temp_F (redundant copy of mixer_temp_C), "
     "dsc_onset_C (LEAKAGE: ~Tg-8 degC, only exists once the recipe has been measured), lap_delta_s (leakage: result of the track test)")

# missing filler: fill with the median of the training blends (also used for candidates)
med_filler = blends["filler_phr"].median()
for d in (blends, cands):
    d["filler_phr"] = d["filler_phr"].fillna(med_filler)
note(f"filler_phr gaps (text '-', 999) filled with median {med_filler:.1f}; cure_time_min/mixer_temp_C not used as inputs (see exploration)")

# track tests
def clean_circuit(s): return s.astype(str).str.strip().str.title()
def clean_bool(s):
    m = {"1": 1, "yes": 1, "y": 1, "usable": 1, "0": 0, "no": 0, "n": 0, "not usable": 0}
    return s.astype(str).str.strip().str.lower().map(m)
tests["blend_id"] = tests["blend_id"].astype(str).str.strip()
tests["circuit"] = clean_circuit(tests["circuit"])
cands["circuit"] = clean_circuit(cands["circuit"])
tests["T_tread"] = to_num(tests["T_tread_C"])
cands["T_tread"] = to_num(cands["T_tread_C"])
for d, nm in ((tests, "track_tests"), (cands, "candidates")):
    k = d["T_tread"] > 200
    d.loc[k, "T_tread"] -= K0
    note(f"{nm}: {int(k.sum())} tread temperatures >200 are Kelvin -> degC")
tests["usable"] = clean_bool(tests["race_usable"])
n0 = len(tests); tests = tests.dropna(subset=["usable", "T_tread"]).drop_duplicates(["blend_id", "circuit", "T_tread", "usable"])
note(f"track_tests: labels harmonised (yes/Y/1/usable ...), circuit names normalised; {n0 - len(tests)} rows dropped (missing label or duplicate)")
tests = tests.merge(blends[["blend_id", "Tg"] + W], on="blend_id", how="left").dropna(subset=["Tg"])
tests["delta"] = tests["T_tread"] - tests["Tg"]

# ---------------------------------------------------------------- 2. EXPLORE
meas = blends.dropna(subset=["Tg"]).reset_index(drop=True)
print("\n=== EXPLORATION ===")
print(meas[W + ["filler_phr", "cure_time_min", "mixer_temp_C", "Tg"]].describe().round(3).T)
print("\ncorrelation with Tg:\n", meas[W + ["filler_phr", "cure_time_min", "mixer_temp_C"]].corrwith(meas["Tg"]).round(3))
print("\nclass counts:", tests["usable"].value_counts().to_dict(), "| tests per blend:", tests.groupby("blend_id").size().describe()[["min", "mean", "max"]].round(1).to_dict())
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].hist(meas["Tg"], 30); ax[0].set_xlabel("Tg [C]")
ax[1].hist(tests.loc[tests.usable == 1, "delta"], 30, alpha=.6, label="usable")
ax[1].hist(tests.loc[tests.usable == 0, "delta"], 30, alpha=.6, label="not usable"); ax[1].set_xlabel("T_tread - Tg [K]"); ax[1].legend()
ax[2].scatter(tests["Tg"], tests["T_tread"], c=tests["usable"], cmap="coolwarm", s=10); ax[2].set_xlabel("Tg"); ax[2].set_ylabel("T_tread")
plt.tight_layout(); plt.savefig("figs_A/explore.png", dpi=120); plt.close()

# ---------------------------------------------------------------- 3. PART 1 - REGRESSION
print("\n=== PART 1: Tg regression (10x repeated 5-fold CV, one row per blend) ===")
feats = W + ["filler_phr"]
X, y = meas[feats].values, meas["Tg"].values
yK = y + K0

class FoxRegressor(BaseEstimator, RegressorMixin):
    """Fox-type law:  1/Tg_K = sum_i w_i / Tg_i  (+ filler term).  Linear in 1/Tg_K, so fitted by
    least squares on the reciprocal temperature; the coefficients are 1/Tg of each pure component.
    No intercept: the six mass fractions sum to 1, so they already play that role.
    Columns of X: the six fractions W, then filler_phr (scaled by 1/100)."""
    def __init__(self, filler=True): self.filler = filler
    def _X(self, X): return np.c_[X[:, :6], X[:, 6] / 100] if self.filler else X[:, :6]
    def fit(self, X, yC):
        self.m = LinearRegression(fit_intercept=False).fit(self._X(X), 1 / (yC + K0)); return self
    def predict(self, X): return 1 / self.m.predict(self._X(X)) - K0

models = {
    "Linear (weights+filler)": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Fox 1/Tg (physics)": FoxRegressor(),
    "RandomForest": RandomForestRegressor(300, min_samples_leaf=2, random_state=RNG),
    "GradBoost": GradientBoostingRegressor(random_state=RNG, n_estimators=300, learning_rate=0.05, max_depth=2),
}
def repeated_cv_pred(model, X, y, reps=10):
    preds = []
    for r in range(reps):
        p = np.zeros_like(y, float)
        for tr, te in KFold(5, shuffle=True, random_state=r).split(X):
            p[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])   # fresh, unfitted copy per fold
        preds.append(p)
    return np.array(preds)
res = {}
for name, mdl in models.items():
    P = repeated_cv_pred(mdl, X, y)
    r2 = [r2_score(y, p) for p in P]; rm = [mean_squared_error(y, p) ** .5 for p in P]
    ma = [mean_absolute_error(y, p) for p in P]
    res[name] = P.mean(0)
    print(f"{name:26s} R2 = {np.mean(r2):.3f} +/- {np.std(r2):.3f}   RMSE = {np.mean(rm):.2f} +/- {np.std(rm):.2f} K   MAE = {np.mean(ma):.2f} K")
best_name = max(res, key=lambda k: r2_score(y, res[k]))
print("best by CV R2:", best_name)

# hyper-parameter analysis (validation curves: one 5-fold CV per setting; not nested, so only a sensitivity check)
print("\nRandomForest min_samples_leaf analysis (5-fold CV R2):")
for leaf in (1, 2, 5, 10, 20):
    p = cross_val_predict(RandomForestRegressor(300, min_samples_leaf=leaf, random_state=RNG), X, y, cv=KFold(5, shuffle=True, random_state=0))
    print(f"  leaf={leaf:2d}  R2={r2_score(y, p):.3f}")
print("Ridge alpha analysis:")
for a in (0.01, 0.1, 1, 10, 100):
    p = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=a)), X, y, cv=KFold(5, shuffle=True, random_state=0))
    print(f"  alpha={a:<6} R2={r2_score(y, p):.3f}")

fox = FoxRegressor().fit(X, y)
pureTg = 1 / fox.m.coef_[:6] - K0
print("\nFox-model implied pure-component Tg [C] (what the model learned):")
for n, t in zip(W, pureTg): print(f"  {n:8s} {t:7.1f}")
print(f"  filler coefficient on 1/Tg: {fox.m.coef_[6]:+.2e} per phr/100 -> effect on Tg ~ {-fox.m.coef_[6] * (np.mean(yK) ** 2) * 0.1:+.2f} K per 10 phr (local)")
# no intercept: the fractions sum to 1, so an intercept would make the coefficients non-unique
lin = LinearRegression(fit_intercept=False).fit(X, y)
print("Plain linear-mixing coefficients (fraction coefs = implied pure-component Tg in C; filler in K per phr):",
      {f: round(float(c), 2 if f == "filler_phr" else 1) for f, c in zip(feats, lin.coef_)})
plt.figure(figsize=(5, 5)); plt.scatter(y, res[best_name], s=8); lim = [y.min(), y.max()]; plt.plot(lim, lim, "k--")
plt.xlabel("measured Tg"); plt.ylabel("CV prediction"); plt.title(best_name); plt.tight_layout(); plt.savefig("figs_A/regression_cv.png", dpi=120); plt.close()
resid = y - res[best_name]; sd_tg = resid.std(ddof=1)
print(f"CV residual sd of best model: {sd_tg:.2f} K  (used as the Tg uncertainty for candidates)")

# ---------------------------------------------------------------- 4. PART 2 - CLASSIFICATION
print("\n=== PART 2: race_usable (GroupKFold by blend, no recipe in both train and test) ===")
groups = tests["blend_id"].values; yc = tests["usable"].values.astype(int)
cv = GroupKFold(5)
class WindowClassifier(BaseEstimator, ClassifierMixin):
    """Physics model with 4 parameters (two edges, edge width, plateau height): usable iff  lo < T_tread - Tg < hi
    (too close to Tg = too stiff/cold, too far above = too soft, graining/blistering).
    Soft edges: P = max_p * sigmoid((d-lo)/s) * sigmoid((hi-d)/s), fitted by log-loss."""
    def _p(self, th, d):
        lo, hi, ls, lm = th; s = np.exp(ls); mp = 1 / (1 + np.exp(-lm))
        return mp * 1 / (1 + np.exp(-(d - lo) / s)) * 1 / (1 + np.exp(-(hi - d) / s))
    def fit(self, X, y):
        d = np.asarray(X).ravel(); y = np.asarray(y)
        def nll(th):
            p = np.clip(self._p(th, d), 1e-6, 1 - 1e-6); return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        best = min((minimize(nll, [lo, hi, np.log(3), 3.0], method="Nelder-Mead", options={"maxiter": 4000})
                    for lo in (130, 140) for hi in (170, 180)), key=lambda r: r.fun)
        self.th_ = best.x; self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X):
        p = self._p(self.th_, np.asarray(X).ravel()); return np.c_[1 - p, p]
    def predict(self, X): return (self.predict_proba(X)[:, 1] > .5).astype(int)

clfs = {
    "Logistic on delta=T_tread-Tg": (make_pipeline(StandardScaler(), LogisticRegression()), ["delta"]),
    "Logistic on delta + delta^2": (make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(C=1e4, max_iter=5000)), ["delta"]),
    "Window lo<delta<hi (physics)": (WindowClassifier(), ["delta"]),
    "Tree depth<=3 on delta": (DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=RNG), ["delta"]),
    "Random forest, everything": (RandomForestClassifier(300, random_state=RNG), W + ["T_tread", "Tg"]),
    "Random forest, recipe+T_tread only": (RandomForestClassifier(300, random_state=RNG), W + ["T_tread"]),
}
for name, (m, cols) in clfs.items():
    Xc = tests[cols].values; pr = np.zeros(len(yc))
    for tr, te in cv.split(Xc, yc, groups):
        pr[te] = clone(m).fit(Xc[tr], yc[tr]).predict_proba(Xc[te])[:, 1]
    print(f"{name:36s} acc={accuracy_score(yc, pr > .5):.3f} F1={f1_score(yc, pr > .5):.3f} AUC={roc_auc_score(yc, pr):.3f}")
# depth analysis for tree
print("tree depth analysis (grouped CV accuracy):")
for dpt in (1, 2, 3, 5, 8):
    pr = np.zeros(len(yc))
    for tr, te in cv.split(tests[["delta"]], yc, groups):
        pr[te] = DecisionTreeClassifier(max_depth=dpt, min_samples_leaf=5, random_state=0).fit(tests[["delta"]].values[tr], yc[tr]).predict(tests[["delta"]].values[te])
    print(f"  depth={dpt}  acc={accuracy_score(yc, pr):.3f}")
stump = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=RNG).fit(tests[["delta"]], yc)
thr = sorted(t for t in stump.tree_.threshold if t != -2)
print("learned rule (depth-2 tree thresholds on T_tread - Tg, K):", np.round(thr, 1))
print("  usable fraction by delta bin:\n", tests.groupby(pd.cut(tests.delta, np.arange(100, 210, 10)))["usable"].agg(["mean", "size"]).round(2))
plt.figure(figsize=(6, 4)); plt.scatter(tests.delta, yc + np.random.default_rng(0).normal(0, .03, len(yc)), s=6)
plt.xlabel("T_tread - Tg [K]"); plt.ylabel("usable"); plt.tight_layout(); plt.savefig("figs_A/delta_vs_usable.png", dpi=120); plt.close()

# final classifier: the 4-parameter window model (simple, physical, as good as any other model)
final_clf = WindowClassifier().fit(tests[["delta"]].values, yc)
lo_, hi_ = final_clf.th_[:2]
print(f"FINAL RULE: a compound is race-usable when  {lo_:.0f} K < T_tread - Tg < {hi_:.0f} K  (edge softness {np.exp(final_clf.th_[2]):.1f} K, max P {1/(1+np.exp(-final_clf.th_[3])):.2f})")

# ---------------------------------------------------------------- 5. PART 3 - CANDIDATES
print("\n=== PART 3: candidates ===")
reg = clone(models[best_name]).fit(X, y)
Xc = cands[feats].values
tg_hat = reg.predict(Xc)
rng = np.random.default_rng(RNG)
p_mc = np.zeros(len(cands)); tg_lo = np.zeros(len(cands)); tg_hi = np.zeros(len(cands))
for i in range(len(cands)):
    draws = tg_hat[i] + rng.normal(0, sd_tg, 2000)           # propagate Tg prediction error
    p_mc[i] = final_clf.predict_proba((cands["T_tread"].iloc[i] - draws).reshape(-1, 1))[:, 1].mean()
out = cands[["blend_id", "circuit", "T_tread"]].copy()
out["Tg_pred_C"] = tg_hat.round(1); out["Tg_pm95"] = round(1.96 * sd_tg, 1)
out["delta_pred"] = (cands["T_tread"] - tg_hat).round(1)
out["P_usable"] = p_mc.round(3)
out["confidence"] = np.where((out.P_usable > .8) | (out.P_usable < .2), "high", np.where((out.P_usable > .65) | (out.P_usable < .35), "medium", "low"))
out["recommend"] = out.P_usable >= 0.7
out = out.sort_values(["circuit", "P_usable"], ascending=[True, False])
out.to_csv("candidates_A_predictions.csv", index=False)
print(out.to_string(index=False))
print("\nRecommended per circuit (P_usable >= 0.7):")
for c, g in out[out.recommend].groupby("circuit"): print(f"  {c}: {', '.join(g.blend_id)}")
print("\nExtrapolation check: candidate inputs outside training range:",
      {f: int(((cands[f] < meas[f].min()) | (cands[f] > meas[f].max())).sum()) for f in feats})
with open("cleaning_log_A.txt", "w") as fh:
    fh.write("\n".join(log))
