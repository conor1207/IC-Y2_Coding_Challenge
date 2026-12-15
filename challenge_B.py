"""Challenge B - Velodrome Materials alloys.

Run:  python challenge_B.py [path/to/velodrome_alloys.xlsx]
Reads only sheets samples, candidates, elements (the hidden sheet `_analysis_notes` is NOT used).
Outputs: printed report + candidates_B_predictions.csv + figures in ./figs_B
"""
import sys, os, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix,
                             r2_score, mean_squared_error, mean_absolute_error)

RNG = 0
PATH = sys.argv[1] if len(sys.argv) > 1 else "velodrome_alloys.xlsx"
os.makedirs("figs_B", exist_ok=True)
log = []
def note(m): log.append(m); print("[clean]", m)

# ---------------------------------------------------------------- 1. LOAD + CLEAN
raw = pd.read_excel(PATH, sheet_name=["samples", "candidates", "elements"], dtype=object)
S, C, E = raw["samples"].copy(), raw["candidates"].copy(), raw["elements"].copy()
for c in ["radius_pm", "electronegativity", "valence", "shear_modulus_GPa", "melting_point_K", "density_g_cm3"]:
    E[c] = pd.to_numeric(E[c])
E["element"] = E["element"].astype(str).str.strip(); E["structure"] = E["structure"].astype(str).str.strip().str.upper()
E = E.set_index("element")

def num(s):
    s = s.astype(str).str.strip().str.replace(",", ".", regex=False)
    s = s.where(~s.str.lower().isin(["-", "?", "missing", "nan", "n/a", ""]))
    return pd.to_numeric(s, errors="coerce")

for d in (S, C):
    for c in ("solvent", "solute"): d[c] = d[c].astype(str).str.strip()
    d["solute_at_pct"] = num(d["solute_at_pct"])
S["anneal_T_C"] = num(S["anneal_T_C"])

# --- element properties: the elements sheet is the reference. Report disagreements, then overwrite.
def props(d):
    out = pd.DataFrame(index=d.index)
    for side in ("solvent", "solute"):
        el = E.reindex(d[side])
        out[f"r_{side}"] = el["radius_pm"].values; out[f"chi_{side}"] = el["electronegativity"].values
        out[f"val_{side}"] = el["valence"].values; out[f"str_{side}"] = el["structure"].values
        out[f"G_{side}"] = el["shear_modulus_GPa"].values; out[f"rho_{side}"] = el["density_g_cm3"].values
        out[f"Tm_{side}"] = el["melting_point_K"].values
    return out
P = props(S)
chk = {
    "r_solvent_pm": (num(S["r_solvent_pm"]), P.r_solvent), "r_solute_pm": (num(S["r_solute_pm"]), P.r_solute),
    "chi_solute": (num(S["chi_solute"]), P.chi_solute), "G_solvent_GPa": (num(S["G_solvent_GPa"]), P.G_solvent),
    "valence_solute": (num(S["valence_solute"]), P.val_solute), "density_solvent": (num(S["density_solvent_g_cm3"]), P.rho_solvent),
}
for k, (a, b) in chk.items():
    bad = (~np.isclose(a, b, rtol=0.01)) & a.notna()
    miss = a.isna()
    note(f"{k}: {int(miss.sum())} missing markers, {int(bad.sum())} values disagree with `elements` sheet "
         f"(e.g. radius given in Angstrom instead of pm) -> all element properties are taken from `elements`")
unk = set(S.solute) - set(E.index) | set(S.solvent) - set(E.index)
assert not unk, f"unknown elements: {unk}"
S = pd.concat([S[["sample_id", "solvent", "solute", "solute_at_pct", "anneal_T_C", "furnace_id", "supplier", "solid_solution",
                  "strength_increase_MPa", "qc_strength_check_MPa"]], P], axis=1)
S["strength"] = num(S["strength_increase_MPa"])

# --- labels
lab = {"y": 1, "yes": 1, "1": 1, "single phase": 1, "n": 0, "no": 0, "0": 0, "two-phase": 0}
S["ss"] = S["solid_solution"].astype(str).str.strip().str.lower().map(lab)
note(f"solid_solution labels harmonised (Y/yes/1/single phase -> 1; N/no/0/two-phase -> 0); {int(S.ss.isna().sum())} unlabeled rows dropped")

# --- duplicates + impossible values
n0 = len(S); S = S.drop_duplicates(subset=[c for c in S.columns if c != "sample_id"]).drop_duplicates("sample_id")
note(f"{n0 - len(S)} duplicate rows removed")
bad_c = ~S["solute_at_pct"].between(0.01, 50)
note(f"{int(bad_c.sum())} rows with missing or impossible/implausible solute_at_pct (negative or >50) dropped: {sorted(S.loc[bad_c,'solute_at_pct'].tolist())}")
S = S[~bad_c & S.ss.notna()].reset_index(drop=True)
S["ss"] = S["ss"].astype(int)

note("NOT used as inputs: sample_id, furnace_id, supplier, anneal_T_C, date_tested (irrelevant to whether atoms dissolve); "
     "r_solute_A (duplicate of radius in Angstrom); qc_strength_check_MPa (LEAKAGE: a second measurement of the target itself, "
     "does not exist for an unmade candidate); Tm/density only used where physically meaningful")

# --- features from the physics
def feats(d):
    f = pd.DataFrame(index=d.index)
    f["dr"] = (d.r_solute - d.r_solvent) / d.r_solvent                  # signed relative size mismatch
    f["abs_dr"] = f["dr"].abs()
    f["same_struct"] = (d.str_solute == d.str_solvent).astype(int)
    f["d_chi"] = (d.chi_solute - d.chi_solvent).abs()
    f["d_val"] = (d.val_solute - d.val_solvent).abs()
    f["c"] = d.solute_at_pct                                              # solubility limit shrinks with misfit
    f["dxc"] = f["abs_dr"] * f["c"]
    f["G"] = d.G_solvent
    return f
F = feats(S)

# ---------------------------------------------------------------- 2. EXPLORE
print("\n=== EXPLORATION ===")
print("class balance (1=solid solution):", S.ss.value_counts().to_dict())
print(pd.concat([F, S.ss], axis=1).groupby("ss").mean().round(3).T)
print("\ncorrelation of features with label:\n", F.corrwith(S.ss).round(3))
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(F.abs_dr * 100, F.d_chi, c=S.ss, cmap="coolwarm", s=10); ax[0].set_xlabel("|size mismatch| [%]"); ax[0].set_ylabel("|d chi|")
for k, g in S.groupby("ss"): ax[1].hist(F.loc[g.index, "abs_dr"] * 100, 30, alpha=.6, label=f"ss={k}")
ax[1].set_xlabel("|size mismatch| [%]"); ax[1].legend()
ax[2].scatter(F.same_struct + np.random.default_rng(0).normal(0, .04, len(F)), F.abs_dr * 100, c=S.ss, cmap="coolwarm", s=10); ax[2].set_xlabel("same structure")
plt.tight_layout(); plt.savefig("figs_B/explore_class.png", dpi=120); plt.close()

# ---------------------------------------------------------------- 3. PART 1 - CLASSIFICATION
print("\n=== PART 1: solid-solution classifier (stratified 5-fold, 10 repeats) ===")
y = S.ss.values
sets = {
    "abs_dr only": ["abs_dr"],
    "HR": ["abs_dr", "same_struct", "d_chi", "c", "dxc"],
}
raw_cols = pd.DataFrame({"r_solvent": S.r_solvent, "r_solute": S.r_solute, "chi_solvent": S.chi_solvent, "chi_solute": S.chi_solute,
                         "val_solvent": S.val_solvent, "val_solute": S.val_solute, "G": S.G_solvent, "Tm": S.Tm_solvent, "c": S.solute_at_pct,
                         "anneal": S.anneal_T_C.fillna(S.anneal_T_C.median()), "furnace": S.furnace_id.str[-1].astype(int)})
cands_cls = {
    "Logistic (HR features)": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")), F[sets["HR"]]),
    "Logistic (abs_dr only)": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")), F[["abs_dr"]]),
    "Tree depth 3 (HR features)": (DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=RNG), F[sets["HR"]]),
    "Random forest (HR features)": (RandomForestClassifier(300, class_weight="balanced", random_state=RNG), F[sets["HR"]]),
    "Random forest (raw columns + furnace/anneal)": (RandomForestClassifier(300, class_weight="balanced", random_state=RNG), raw_cols),
    "Tm_solvent single split (decoy)": (DecisionTreeClassifier(max_depth=1, class_weight="balanced"), raw_cols[["Tm"]]),
}
def cv_scores(model, X, y, reps=10):
    sc, oof = [], np.zeros(len(y))
    for r in range(reps):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            p[te] = clone(model).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        sc.append([accuracy_score(y, p > .5), balanced_accuracy_score(y, p > .5), f1_score(y, p > .5), roc_auc_score(y, p)]); oof += p / reps
    return np.array(sc), oof
print(f"{'model':46s} acc    bal.acc  F1     AUC  (mean over repeats)")
oofs = {}
for n, (m, X) in cands_cls.items():
    sc, oofs[n] = cv_scores(m, X, y); mu, sd = sc.mean(0), sc.std(0)
    print(f"{n:46s} {mu[0]:.3f}  {mu[1]:.3f}    {mu[2]:.3f}  {mu[3]:.3f}  (+/- {sd[3]:.3f} AUC)")
print("majority-class baseline accuracy:", round(max(y.mean(), 1 - y.mean()), 3))
print("tree depth analysis (HR features, balanced accuracy):")
Xhr = F[sets["HR"]]
for dpt in (1, 2, 3, 4, 6, None):
    sc, _ = cv_scores(DecisionTreeClassifier(max_depth=dpt, min_samples_leaf=5, class_weight="balanced", random_state=RNG), Xhr, y, reps=3)
    print(f"  depth={dpt}: bal.acc={sc[:, 1].mean():.3f}")
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, class_weight="balanced", random_state=RNG).fit(Xhr, y)
print("\nlearned rules (depth 3):\n" + export_text(tree, feature_names=list(Xhr.columns)))
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xhr, y)
print("logistic coefficients on standardised features:", {k: round(float(v), 2) for k, v in zip(Xhr.columns, lr[-1].coef_[0])})
print("confusion matrix (CV, logistic HR, rows=true):\n", confusion_matrix(y, oofs["Logistic (HR features)"] > .5))

# ---------------------------------------------------------------- 4. PART 2 - REGRESSION
print("\n=== PART 2: strength increase (single-phase rows only) ===")
R = S[(S.ss == 1) & S.strength.notna()].copy(); FR = F.loc[R.index]
print(f"{len(R)} single-phase rows with a measured strength.")
no_with = S[(S.ss == 0) & S.strength.notna()]
print(f"NOTE: {len(no_with)} rows labelled NOT single-phase also carry a strength value; they are excluded (the question only applies to solid solutions).")
yr = R.strength.values
print("strength describe:", R.strength.describe().round(1).to_dict(), "| rows <=0:", int((yr <= 0).sum()))
above = R.strength > 3
print("corr (log-log, rows above noise floor) of strength with G, |dr|, c:",
      {k: round(float(np.corrcoef(np.log(FR.loc[above, k].clip(lower=.005)), np.log(R.strength[above]))[0, 1]), 3) for k in ("G", "abs_dr", "c")})

Xp = FR[["G", "abs_dr", "c"]].copy()
Xp["abs_dr"] = Xp["abs_dr"].clip(lower=0.005)   # |dr|=0 (equal radii) would break logs / powers
NOISE_FLOOR = 3.0                               # MPa: below this the signal is measurement noise (values scatter around 0, some negative)
def power_law(X, A, a, b, g):  # sigma = A * G^a * dr^b * c^g
    return A * X[0] ** a * X[1] ** b * X[2] ** g
class PowerLaw:
    """sigma = A G^a |dr|^b c^g fitted by nonlinear least squares in MPa (additive noise, so no log of noisy values)."""
    def get_params(self, deep=True): return {}
    def set_params(self, **p): return self
    def fit(self, X, y):
        Xv = np.maximum(np.asarray(X, float), 1e-6)
        self.p_, _ = curve_fit(lambda X_, A, a, b, g: power_law(X_, A, a, b, g), Xv.T, y, p0=[10, .6, 1, .4],
                               bounds=([0, 0, 0, 0], [1e4, 3, 4, 2]), maxfev=50000); return self
    def predict(self, X): return power_law(np.maximum(np.asarray(X, float), 1e-6).T, *self.p_)
class LogLinear:
    """log(sigma) = log A + a log G + b log|dr| + g log c  by OLS in log space, fitted on rows above the noise floor."""
    def get_params(self, deep=True): return {}
    def set_params(self, **p): return self
    def fit(self, X, y):
        m = np.asarray(y) > NOISE_FLOOR
        self.m = LinearRegression().fit(np.log(np.maximum(np.asarray(X, float)[m], 1e-6)), np.log(np.asarray(y)[m])); return self
    def predict(self, X): return np.exp(self.m.predict(np.log(np.maximum(np.asarray(X, float), 1e-6))))
regs = {
    "Linear on raw G, |dr|, c": (make_pipeline(StandardScaler(), LinearRegression()), Xp),
    "Log-linear (power law, OLS in logs)": (LogLinear(), Xp),
    "Power law (nonlinear LSQ)": (PowerLaw(), Xp),
    "Random forest (G,|dr|,c)": (RandomForestRegressor(300, min_samples_leaf=3, random_state=RNG), Xp),
    "Gradient boosting (G,|dr|,c)": (GradientBoostingRegressor(n_estimators=300, learning_rate=.05, max_depth=2, random_state=RNG), Xp),
    "Random forest (all features)": (RandomForestRegressor(300, min_samples_leaf=3, random_state=RNG), FR),
}
def cv_reg(m, X, y, reps=10):
    out, oof = [], np.zeros(len(y))
    for r in range(reps):
        p = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=r).split(X):
            p[te] = clone(m).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        out.append([r2_score(y, p), mean_squared_error(y, p) ** .5, mean_absolute_error(y, p)]); oof += p / reps
    return np.array(out), oof
# R2 is unitless, computed on the MPa scale, so it is dominated by the few very strong alloys
print(f"{'model':40s} R2            RMSE [MPa]   MAE [MPa]")
roofs = {}
for n, (m, X) in regs.items():
    sc, roofs[n] = cv_reg(m, X, yr); print(f"{n:40s} {sc[:,0].mean():.3f}+/-{sc[:,0].std():.3f}  {sc[:,1].mean():6.1f}      {sc[:,2].mean():6.1f}")
pl = PowerLaw().fit(Xp, yr)
print(f"\nPower-law fit:  sigma = {pl.p_[0]:.3g} * G^{pl.p_[1]:.2f} * |dr|^{pl.p_[2]:.2f} * c^{pl.p_[3]:.2f}   (physics expects c exponent < 1)")
best_reg = max(roofs, key=lambda k: r2_score(yr, roofs[k])); print("best by CV R2:", best_reg)
res_reg = yr - roofs[best_reg]; print(f"CV residual sd = {res_reg.std(ddof=1):.1f} MPa; relative RMSE on strength>20: {np.sqrt(np.mean((res_reg[yr>20]/yr[yr>20])**2)):.2f}")
plt.figure(figsize=(5, 5)); plt.scatter(yr, roofs[best_reg], s=8); plt.plot([0, yr.max()], [0, yr.max()], "k--")
plt.xlabel("measured"); plt.ylabel("CV prediction"); plt.title(best_reg); plt.tight_layout(); plt.savefig("figs_B/regression_cv.png", dpi=120); plt.close()

# ---------------------------------------------------------------- 5. PART 3 - CANDIDATES
print("\n=== PART 3: candidates ===")
Pc = props(C); Cc = pd.concat([C[["candidate_id", "solvent", "solute", "solute_at_pct"]], Pc], axis=1)
Fc = feats(Cc)
cls_final = clone(cands_cls["Logistic (HR features)"][0]).fit(Xhr, y)
forest_final = clone(cands_cls["Random forest (HR features)"][0]).fit(Xhr, y)
p_lr = cls_final.predict_proba(Fc[Xhr.columns])[:, 1]; p_rf = forest_final.predict_proba(Fc[Xhr.columns])[:, 1]
reg_final = clone(regs[best_reg][0]).fit(regs[best_reg][1], yr)
Xcr = Fc[regs[best_reg][1].columns].copy()
if "abs_dr" in Xcr: Xcr["abs_dr"] = Xcr["abs_dr"].clip(lower=0.005)
strength_hat = reg_final.predict(Xcr)
# bootstrap for uncertainty of strength prediction
rng = np.random.default_rng(RNG); boots = []
for b in range(300):
    i = rng.integers(0, len(yr), len(yr))
    boots.append(clone(regs[best_reg][0]).fit(regs[best_reg][1].iloc[i], yr[i]).predict(Xcr))
boots = np.array(boots); lo, hi = np.percentile(boots, [5, 95], axis=0)
out = pd.DataFrame({"candidate_id": C["candidate_id"], "base": C["solvent"], "solute": C["solute"], "at_pct": C["solute_at_pct"],
                    "P_solid_sol_logistic": p_lr.round(3), "P_solid_sol_forest": p_rf.round(3),
                    "strength_MPa": strength_hat.round(0), "strength_90ci_lo": lo.round(0), "strength_90ci_hi": hi.round(0),
                    "density": Cc.rho_solvent.values})
out["P_ss"] = (out[["P_solid_sol_logistic", "P_solid_sol_forest"]].mean(axis=1)).round(3)
out["specific_strength"] = (strength_hat / out.density).round(1)          # MPa per (g/cm3); density = base metal only
out["expected_specific"] = (out.P_ss * out.specific_strength).round(1)   # penalise doubtful solid solutions
out["in_range"] = ((C.solute_at_pct.astype(float) >= S.solute_at_pct.min()) & (C.solute_at_pct.astype(float) <= S.solute_at_pct.max()))
ok = out[(out.P_ss > .5)].sort_values("expected_specific", ascending=False)
print(out.sort_values("expected_specific", ascending=False).head(15).to_string(index=False))
print("\nTOP 3 for a light frame (P(solid solution)>0.5, ranked by P x strength/density):")
print(ok.head(3)[["candidate_id", "base", "solute", "at_pct", "P_ss", "strength_MPa", "strength_90ci_lo", "strength_90ci_hi", "density", "specific_strength"]].to_string(index=False))
print("NOTE: the 90% interval is a bootstrap of the fitted curve only (model uncertainty); a single new alloy also "
      f"scatters around it by roughly the CV residual sd ({res_reg.std(ddof=1):.0f} MPa).")
print(f"\n{int((out.P_ss > .5).sum())} of {len(out)} candidates predicted to be single-phase.")
out.sort_values("expected_specific", ascending=False).to_csv("candidates_B_predictions.csv", index=False)
with open("cleaning_log_B.txt", "w") as fh:
    fh.write("\n".join(log))
