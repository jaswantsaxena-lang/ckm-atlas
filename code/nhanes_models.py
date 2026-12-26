"""CKM Atlas, step 1: NHANES prediction models.

Fits survey-weighted logistic models on the Paper 1 cohort (NHANES 2017-2023 adults aged 30-79 without
ASCVD) that give, for any age, sex and race/ethnicity group:
  - the share eligible for a PREVENT statin check (no current lipid-lowering therapy),
  - among them, the shares with diagnosed or measured diabetes and with hypertension,
  - and, given diabetes and hypertension status, the shares with albuminuria (UACR >= 30 mg/g)
    and whose 2026 PREVENT 10-year ASCVD risk tier changes when UACR is added.
County estimates (step 2) apply these models to Census populations.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

RACES = ["White", "Black", "Hispanic", "Other"]           # Census-compatible groups
TIER_CUTS = [0.03, 0.05, 0.10]                            # 2026 ACC/AHA PREVENT 10-yr ASCVD tiers


def race4(s):
    return np.select([s == "Non-Hispanic White", s == "Non-Hispanic Black", s == "Hispanic"],
                     ["White", "Black", "Hispanic"], "Other")


def load_p1(path):
    d = pd.read_csv(path)
    d["race4"] = race4(d.race_grp)
    d["htn"] = ((d.bp_tx == 1) | (d.sbp >= 130)).astype(int)     # same rule as Paper 1
    d["elig"] = (d.chol_tx == 0).astype(int)                     # Paper 1 analytic population
    t0 = np.digitize(d.prevent10, TIER_CUTS)
    t1 = np.digitize(d.prevent10_uacr, TIER_CUTS)
    d["tier_change"] = (t0 != t1).astype(int)
    d["tier_up"] = (t1 > t0).astype(int)
    return d


def design(age, female, race, dm=None, htn=None):
    """Design matrix: age spline (linear + quadratic + 65+ slope), sex, race, and optionally diabetes/HTN."""
    a = (np.asarray(age, float) - 55) / 10
    cols = [a, a ** 2, np.maximum(np.asarray(age, float) - 65, 0) / 10, np.asarray(female, float)]
    race = np.asarray(race)
    cols += [(race == r).astype(float) for r in RACES[1:]]
    cols += [a * np.asarray(female, float)]
    if dm is not None:
        dm, htn = np.asarray(dm, float), np.asarray(htn, float)
        cols += [dm, htn, dm * htn, a * dm, a * htn]
    return np.column_stack(cols)


def fit(X, y, w):
    m = LogisticRegression(C=np.inf, max_iter=5000)        # unpenalized
    m.fit(X, y, sample_weight=w / w.mean())
    return m


def fit_all(d):
    """Return a dict of fitted models. d: cohort from load_p1 (or a bootstrap resample)."""
    w = d.wt.to_numpy()
    M = {"elig": fit(design(d.age, d.female, d.race4), d.elig, w)}
    e = d[d.elig == 1]
    we = e.wt.to_numpy()
    M["dm"] = fit(design(e.age, e.female, e.race4), e.dm, we)
    Xh = np.column_stack([design(e.age, e.female, e.race4), e.dm])
    M["htn"] = fit(Xh, e.htn, we)
    Xo = design(e.age, e.female, e.race4, e.dm, e.htn)
    for k in ["albuminuria", "tier_change", "tier_up"]:
        M[k] = fit(Xo, e[k], we)
    return M


def psu_bootstrap(d, rng):
    """Resample PSUs with replacement within each design stratum (pooled cycles)."""
    parts = []
    for s, g in d.groupby("stratum"):
        psus = g.psu.unique()
        pick = rng.choice(psus, size=len(psus), replace=True)
        for j, p in enumerate(pick):
            parts.append(g[g.psu == p].assign(psu=f"{p}_{j}"))
    return pd.concat(parts, ignore_index=True)


def predict_cells(M, cells):
    """cells: DataFrame with age, female, race4. Returns per-person-in-cell probabilities for the 4 dm x htn strata
    and the outcome probabilities within each stratum."""
    X = design(cells.age, cells.female, cells.race4)
    out = pd.DataFrame(index=cells.index)
    out["p_elig"] = M["elig"].predict_proba(X)[:, 1]
    out["p_dm"] = M["dm"].predict_proba(X)[:, 1]
    for dm in (0, 1):
        out[f"p_htn_dm{dm}"] = M["htn"].predict_proba(np.column_stack([X, np.full(len(X), dm)]))[:, 1]
        for htn in (0, 1):
            Xo = design(cells.age, cells.female, cells.race4, np.full(len(X), dm), np.full(len(X), htn))
            for k in ["albuminuria", "tier_change", "tier_up"]:
                out[f"{k}_{dm}{htn}"] = M[k].predict_proba(Xo)[:, 1]
    return out


if __name__ == "__main__":
    import sys
    d = load_p1(sys.argv[1] if len(sys.argv) > 1 else "../data/cohort_for_model.csv")
    M = fit_all(d)
    e = d[d.elig == 1]
    pr = predict_cells(M, e[["age", "female", "race4"]])
    # in-sample check: model-implied weighted totals vs observed
    w = e.wt.to_numpy()
    pdm = pr.p_dm.to_numpy()
    print("eligible M:", round(w.sum() / 1e6, 2))
    print("diabetes  obs %.3f  model %.3f" % (np.average(e.dm, weights=w), np.average(pdm, weights=w)))
