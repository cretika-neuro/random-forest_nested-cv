# Predicting SRS Total T-score in autistic participants from DTI FA, rsfMRI triple-network FC and polygenic scores.
# Method: random forest, repeated 5-fold CV (10 repeats) with nested inner 5-fold tuning; all preprocessing fit in-fold.
# Written by CR for PSYCH258 final project (stage 2: random forest CV)
#
# Outputs (tables/)
#   2_output_7modelsummary.csv           per model: R2 / RMSE (mean, SD over repeats), mean-only null RMSE, % error drop, repeats beating null
#   2_output_70repeatsummary.csv         per model per repeat (7 x 10): n, R2, RMSE, null RMSE
#   2_output_loomodality.csv             leave-one-modality-out: delta R2 = R2(full) - R2(without modality)
#   2_output_winning_model_50fold.csv    winning hyperparameters of the full model in each of the 50 outer folds
#   2_rf_cv_mixed_model_log.csv          convergence + ICC of every in-fold mixed-model fit
#   (figure: R2 by model and delta R2 by modality; displayed on screen, not saved)

# ------------------------------- 1. set-up
import json
import os
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold, KFold, ParameterGrid

# ---- constants ----
SEED = 123
N_TREES = 500
N_SPLITS, N_REPEATS = 5, 10
N_JOBS = max(1, (os.cpu_count() or 2) - 1)                    # leave one core free

# ---- paths ----
BASE = Path("~/Desktop/claude/psych258").expanduser()
FIG, TAB = BASE / "figures", BASE / "tables"

# ---- data + column map ----
df = pd.read_csv(BASE / "data" / "analytic_dataset.csv")
cm = json.load(open(BASE / "data" / "column_map.json"))
fa, fc, pgs, pcs = cm["DTI"], cm["rsfMRI"], cm["PGS"], cm["PCs"]
OUTCOME = cm["outcome"]                                       # "SRS_TotalTscore"
SITE_SCANNER, SITE, BATCH = "Site_Scanner", "Site", "gt_batch"

# ------------------------------- 2. feature sets
modalities = {"DTI": fa, "rsfMRI": fc, "PGS": pgs}
feature_sets = {name: sum((modalities[m] for m in combo), [])           # 3 single + 3 pairs + 1 full = 7 models
                for k in (1, 2, 3) for combo in combinations(modalities, k)
                for name in [" + ".join(combo)]}
col_to_modality = {c: m for m, cols in modalities.items() for c in cols}
FULL = " + ".join(modalities)                                 # "DTI + rsfMRI + PGS"
without = {m: " + ".join(x for x in modalities if x != m) for m in modalities}   # leave-one-modality-out
ALL_FEATURES = feature_sets[FULL]                             # all 80 columns

# ------------------------------- 3. in-fold preprocessing
# modality -> (fixed covariates, random-effect group); fit on TRAIN rows only, applied unchanged to held-out rows
MIXED_SPEC = {"DTI":    ([],  SITE_SCANNER),                  # FA ~ 1 + (1 | Site_Scanner)
              "rsfMRI": ([],  SITE_SCANNER),                  # FC ~ 1 + (1 | Site_Scanner)
              "PGS":    (pcs, BATCH)}                         # PGS ~ PC1..PC5 + (1 | gt_batch)

mixed_log = []                                                # one record per mixed-model fit: column, converged?, ICC


def mixed_residualize(train, test, cols, fixed_cols, group_col):
    """Per column: fit  col ~ fixed_cols + (1 | group)  on TRAIN only; return residuals (train, test).
       fixed_cols=[] means an intercept-only fixed part, e.g.  FA ~ 1 + (1 | Site_Scanner)."""
    allc = cols + fixed_cols
    mu, sd = train[allc].mean(), train[allc].std(ddof=0)       # TRAIN stats; rescaling helps the optimizer (PGS ~1e-6)
    z_tr, z_te = (train[allc] - mu) / sd, (test[allc] - mu) / sd

    def fixed_X(z):                                            # intercept (+ fixed covariates)
        return np.column_stack([np.ones(len(z)), z[fixed_cols].to_numpy()])
    X_tr, X_te = fixed_X(z_tr), fixed_X(z_te)
    g_tr, g_te = train[group_col].to_numpy(), test[group_col].to_numpy()

    res_tr, res_te = [], []
    for c in cols:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)             # not printed; recorded in mixed_log below
            fit = sm.MixedLM(z_tr[c].to_numpy(), X_tr, groups=g_tr).fit(reml=True)
        group_var = float(np.asarray(fit.cov_re)[0, 0])                     # variance of the group (random) intercepts
        mixed_log.append({"column": c, "converged": bool(fit.converged),
                          "icc": group_var / (group_var + float(fit.scale))})   # share of variance due to the group

        shift = {g: u.iloc[0] for g, u in fit.random_effects.items()}       # group -> its random intercept
        pred_tr = X_tr @ fit.fe_params + np.array([shift.get(g, 0.0) for g in g_tr])
        pred_te = X_te @ fit.fe_params + np.array([shift.get(g, 0.0) for g in g_te])   # unseen group -> shift 0
        res_tr.append(z_tr[c].to_numpy() - pred_tr)
        res_te.append(z_te[c].to_numpy() - pred_te)
    return np.column_stack(res_tr), np.column_stack(res_te)


def preprocess_fold(train, test, feature_cols):
    """Adjust each modality's features (and SRS for Site) with train-only fits. Returns X_train, X_test, y_train, y_test."""
    parts_tr, parts_te = [], []
    for m, (fixed_cols, group_col) in MIXED_SPEC.items():
        cols = [c for c in feature_cols if col_to_modality[c] == m]
        if not cols:
            continue
        res_tr, res_te = mixed_residualize(train, test, cols, fixed_cols, group_col)
        parts_tr.append(pd.DataFrame(res_tr, index=train.index, columns=cols))
        parts_te.append(pd.DataFrame(res_te, index=test.index, columns=cols))
    X_train, X_test = pd.concat(parts_tr, axis=1), pd.concat(parts_te, axis=1)
    r_tr, r_te = mixed_residualize(train, test, [OUTCOME], [], SITE)        # SRS: standardized, adjusted for Site
    return X_train, X_test, r_tr.ravel(), r_te.ravel()


# ------------------------------- 4. random forest + nested CV
def make_rf(max_features, min_samples_leaf):
    return RandomForestRegressor(
        n_estimators=N_TREES,               # 500 trees, fixed (not tuned)
        criterion="squared_error",          # choose the split that most reduces squared error in the child nodes
        max_depth=None,                     # no depth limit; leaf size controls complexity instead
        min_samples_split=2,                # sklearn default; min_samples_leaf is the rule that actually binds
        min_samples_leaf=min_samples_leaf,  # TUNED: fewest people allowed in a leaf
        max_features=max_features,          # TUNED: fraction of features each split may consider
        max_leaf_nodes=None,                # no cap on the number of leaves
        min_impurity_decrease=0.0,          # any error-reducing split is allowed
        bootstrap=True,                     # each tree sees a bootstrap sample of people (bagging)
        max_samples=None,                   # bootstrap sample = full training size
        oob_score=False,                    # not used; we score on held-out people instead
        ccp_alpha=0.0,                      # no pruning; averaging 500 trees handles overfitting
        n_jobs=1,                           # parallelism is over outer splits instead
        random_state=SEED)                  # reproducible trees


PARAM_GRID = {"max_features": [0.25, 1 / 3, 0.5, 1.0],        # 4 x 3 = 12 combinations
              "min_samples_leaf": [3, 5, 10]}


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def prepare_split(tr_idx, te_idx):
    """Preprocess ALL 80 features once for one outer split: the outer fold plus its 5 inner folds.
       Every model later just picks its own columns from these tables."""
    mixed_log.clear()                                          # each worker process has its own log
    train, test = df.iloc[tr_idx], df.iloc[te_idx]
    inner = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    prep = {"test_index": test.index.to_numpy(),
            "outer": preprocess_fold(train, test, ALL_FEATURES),                 # (X_tr, X_te, y_tr, y_te)
            "inner": [preprocess_fold(train.iloc[itr], train.iloc[ival], ALL_FEATURES)
                      for itr, ival in inner.split(train)]}                      # 5 x (X_tr, X_val, y_tr, y_val)
    prep["mixed_log"] = list(mixed_log)                        # send the convergence log back to the main process
    return prep


def tune_rf(prep, feature_cols):
    """Inner CV for one model on the cached inner tables. Returns the winning settings and the score table."""
    rows = []
    for params in ParameterGrid(PARAM_GRID):                                     # each of the 12 combinations
        fold_rmse = []
        for X_tr, X_val, y_tr, y_val in prep["inner"]:                           # each of the 5 inner folds
            rf = make_rf(**params).fit(X_tr[feature_cols], y_tr)                 # fit on inner train
            fold_rmse.append(rmse(y_val, rf.predict(X_val[feature_cols])))       # score on inner validation
        rows.append({**params, **{f"inner{j + 1}": r for j, r in enumerate(fold_rmse)},
                     "mean_rmse": np.mean(fold_rmse)})
    results = pd.DataFrame(rows).sort_values("mean_rmse").reset_index(drop=True)
    return {k: results.loc[0, k] for k in PARAM_GRID}, results                   # lowest mean inner RMSE wins


def fit_outer_fold(prep, feature_cols):
    """One outer fold for one model: tune, refit the winner on all outer-train people, predict the outer test."""
    best, _ = tune_rf(prep, feature_cols)                      # outer test people are never used for tuning
    X_tr, X_te, y_tr, y_te = prep["outer"]
    rf = make_rf(**best).fit(X_tr[feature_cols], y_tr)         # new forest: winning settings, all outer-train people
    return {"test_index": prep["test_index"],
            "pred": rf.predict(X_te[feature_cols]), "y_true": y_te,
            "null": np.full(len(y_te), y_tr.mean()),           # mean-only prediction (training mean)
            "best": best}


def run_model(feature_cols, prepared):
    """Run every prepared outer split for one model (in parallel). Returns one record per outer fold."""
    outs = Parallel(n_jobs=N_JOBS)(delayed(fit_outer_fold)(p, feature_cols) for p in prepared)
    return [{"repeat": i // N_SPLITS + 1, "fold": i % N_SPLITS + 1, **o} for i, o in enumerate(outs)]


def score_by_repeat(records):
    """Pool the 5 outer test folds of each repeat, then one R2 and RMSE per repeat (every person tested once)."""
    rows = []
    for r in sorted({rec["repeat"] for rec in records}):
        recs = [rec for rec in records if rec["repeat"] == r]
        idx = np.concatenate([rec["test_index"] for rec in recs])
        y = np.concatenate([rec["y_true"] for rec in recs])
        pred = np.concatenate([rec["pred"] for rec in recs])
        null = np.concatenate([rec["null"] for rec in recs])
        assert len(np.unique(idx)) == len(idx)                 # nobody is tested twice within a repeat
        rows.append({"repeat": r, "n": len(y),
                     "R2": 1 - np.sum((y - pred) ** 2) / np.sum((y - null) ** 2),    # vs the training-mean predictor
                     "RMSE": rmse(y, pred), "RMSE_null": rmse(y, null)})
    return pd.DataFrame(rows)


def summarize_repeats(scores):
    """Mean and SD across repeats of the per-repeat R2 and RMSE."""
    return pd.Series({"R2_mean": scores["R2"].mean(), "R2_sd": scores["R2"].std(),
                      "RMSE_mean": scores["RMSE"].mean(), "RMSE_sd": scores["RMSE"].std(),
                      "RMSE_null_mean": scores["RMSE_null"].mean()})


# ------------------------------- 5. figure
def make_figure(summary, all_scores):
    INK, GRID, GRAY = "#000000", "#e6e5e1", "#8a8985"                # all text and marks black; light gray only for bars and grid
    MOD_COLOR = {"DTI": "#2a78d6", "rsfMRI": "#eb6834", "PGS": "#1baf7a"}
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    rng = np.random.default_rng(SEED)                                # only used to jitter dots vertically
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})

    # ---- panel A: pooled R2 for each of the 7 models ----
    orderA = summary.sort_values("R2_mean").index.tolist()           # best model ends up on top
    for y, name in enumerate(orderA):
        r2 = all_scores[name]["R2"].to_numpy()
        sd = r2.std(ddof=1)
        axA.barh(y, r2.mean(), height=0.55, color=GRAY, alpha=0.35, zorder=1)                      # mean
        axA.errorbar(r2.mean(), y, xerr=sd, fmt="none", ecolor=INK, elinewidth=1.3, capsize=3, zorder=2)   # +/- SD
        axA.scatter(r2, y + rng.uniform(-0.18, 0.18, len(r2)), s=20, color=INK, edgecolor="white",
                    linewidth=0.6, zorder=3)                                                       # the 10 repeats
        axA.text(max(r2.max(), r2.mean() + sd) + 0.012, y, f"{r2.mean():.3f}", va="center", fontsize=10)
    axA.axvline(0, color=INK, lw=0.8, zorder=0)
    axA.set_yticks(range(len(orderA))); axA.set_yticklabels(orderA)
    axA.set_xlim(-0.10, 0.26)
    axA.set_xlabel("Pooled out-of-fold R²")
    axA.set_title("Predicting SRS Total by Modality Models", fontweight="bold", pad=10)

    # ---- panel B: leave-one-modality-out delta R2 (bottom to top: DTI, rsfMRI, PGS) ----
    orderB = ["DTI", "rsfMRI", "PGS"]
    d_rows = {m: all_scores[FULL]["R2"].to_numpy() - all_scores[without[m]]["R2"].to_numpy() for m in orderB}
    for y, m in enumerate(orderB):
        d = d_rows[m]
        sd = d.std(ddof=1)
        axB.scatter(d, y + rng.uniform(-0.18, 0.18, len(d)), s=30, color=MOD_COLOR[m], edgecolor="white",
                    linewidth=0.6, zorder=3)                                                       # the 10 repeats
        axB.errorbar(d.mean(), y, xerr=sd, fmt="D", color=INK, ecolor=INK, markersize=6,
                     elinewidth=1.3, capsize=3, zorder=4)                                          # mean +/- SD
        axB.text(max(d.max(), d.mean() + sd) + 0.012, y,
                 f"{d.mean():+.3f}  ({int((d > 0).sum())}/10 > 0)", va="center", fontsize=10)     # repeats with delta R2 > 0
    axB.axvline(0, color=INK, lw=0.8, zorder=0)
    axB.set_yticks(range(len(orderB))); axB.set_yticklabels(orderB)
    axB.set_xlim(-0.09, 0.36)
    axB.set_xlabel("ΔR² = R²(full) − R²(without modality)")
    axB.set_title("Unique Contribution of Each Modality", fontweight="bold", pad=10)

    for ax in (axA, axB):
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(rect=(0.025, 0, 1, 1))                          # small left margin for the panel letters

    # panel letters: bold, top-left of each panel (placed from each panel's full extent, tick labels included)
    fig.canvas.draw()
    for ax, letter in ((axA, "A"), (axB, "B")):
        bb = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.text(bb.x0 - 0.012, bb.y1, letter, fontsize=16, fontweight="bold", ha="left", va="top")
    plt.show()                                                       # display only; nothing is saved


# ------------------------------- 6. run everything
def main():
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    assert len(feature_sets) == 7 and len(ALL_FEATURES) == len(set(ALL_FEATURES)) == 80
    print(f"n = {len(df)}, p = {len(ALL_FEATURES)} | {N_REPEATS} repeats x {N_SPLITS} folds, {N_JOBS} cores")

    # outer loop: 10 shuffled repeats x 5 folds = 50 splits (the same 50 for every model)
    splits = list(RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED).split(df))

    # preprocess all 50 outer splits (and their inner folds) once; all 7 models reuse these tables
    t0 = time.perf_counter()
    prepared_all = Parallel(n_jobs=N_JOBS)(delayed(prepare_split)(tr, te) for tr, te in splits)
    print(f"preprocessing done in {time.perf_counter() - t0:.0f} s")

    # all 7 models: tune, refit, predict, score
    all_records, all_scores = {}, {}
    for name, cols in feature_sets.items():
        t0 = time.perf_counter()
        all_records[name] = run_model(cols, prepared_all)
        all_scores[name] = score_by_repeat(all_records[name])
        print(f"{name:22s} done in {time.perf_counter() - t0:3.0f} s | R2 mean {all_scores[name]['R2'].mean():.3f}")

    summary = pd.DataFrame({name: summarize_repeats(s) for name, s in all_scores.items()}).T
    summary["RMSE_drop_pct"] = 100 * (1 - summary["RMSE_mean"] / summary["RMSE_null_mean"])     # % error reduction vs the null
    summary["repeats_beating_null"] = [f"{int((s['RMSE'] < s['RMSE_null']).sum())}/{len(s)}"    # model RMSE < mean-only RMSE
                                       for s in all_scores.values()]
    summary = summary.sort_values("R2_mean", ascending=False)
    print("\n", summary.round(3).to_string())

    # leave-one-modality-out: paired by repeat (same folds)
    rows = []
    for m, rest in without.items():
        delta = all_scores[FULL]["R2"].to_numpy() - all_scores[rest]["R2"].to_numpy()
        rows.append({"dropped": m, "model_without": rest, "delta_R2_mean": delta.mean(),
                     "delta_R2_sd": delta.std(ddof=1), "repeats_positive": int((delta > 0).sum())})
    delta_table = pd.DataFrame(rows).sort_values("delta_R2_mean", ascending=False)
    print("\n", delta_table.round(3).to_string(index=False))

    # winning hyperparameters (full model) and mixed-model diagnostics
    winners = pd.DataFrame([{"repeat": r["repeat"], "fold": r["fold"], **r["best"]} for r in all_records[FULL]])
    mixed = pd.DataFrame([row for p in prepared_all for row in p["mixed_log"]])
    print("\nmixed-model fits converged:", f"{mixed['converged'].mean():.0%}",
          "| median ICC by modality:\n", mixed.groupby(mixed["column"].map(col_to_modality).fillna("SRS"))["icc"].median().round(3))

    # save
    summary.round(4).to_csv(TAB / "2_output_7modelsummary.csv")
    pd.concat(all_scores, names=["model"]).reset_index(level=0).to_csv(TAB / "2_output_70repeatsummary.csv", index=False)
    delta_table.round(4).to_csv(TAB / "2_output_loomodality.csv", index=False)
    winners.to_csv(TAB / "2_output_winning_model_50fold.csv", index=False)
    mixed.to_csv(TAB / "2_rf_cv_mixed_model_log.csv", index=False)
    print(f"\nsaved tables to {TAB}")
    make_figure(summary, all_scores)                           # opens the figure window (last step)


if __name__ == "__main__":        # required: joblib workers re-import this file and must not re-run the analysis
    main()
