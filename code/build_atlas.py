"""CKM Atlas, step 2: county and state estimates.

Synthetic small-area estimation. For every US county:
  1. Census Vintage 2024 population (July 2024) by 5-year age group (30-79), sex and race/ethnicity
     (non-Hispanic White, non-Hispanic Black, Hispanic, other) gives 80 population cells.
  2. NHANES 2017-2023 models (nhanes_models.py) give, per cell, the share eligible for a PREVENT statin check
     (no ASCVD, no lipid-lowering therapy), the shares with diabetes and hypertension, and the shares with
     albuminuria and with a PREVENT risk-tier change when UACR is added, given diabetes/hypertension status.
  3. Local adjustment: the county's CDC PLACES 2025 diabetes and high blood pressure prevalence, in excess of
     what its demography predicts (cross-county regression residual, log-odds scale), shifts the county's
     diabetes and hypertension log-odds by the same amount (Kentucky and Pennsylvania: no PLACES values, no shift).
  4. Kidney failure risk: adults aged 20+ with CKD G3-4 and a 5-year KFRE >= 3% (Paper 2 cohort, NHANES
     2011-2023) per head of the 2024 national population, by age band, sex and race/ethnicity.
  5. Value of universal UACR testing (Paper 1): 5-year payer saving per eligible adult ($12.00 at 30-64,
     $49.58 at 65-79) and lifetime kidney failures averted per 100,000 by diabetes/hypertension group.
Uncertainty: 200 bootstrap resamples of NHANES primary sampling units within strata (models refitted each time).
"""
import sys, json, numpy as np, pandas as pd
from scipy.special import expit, logit
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import nhanes_models as NM

AGEGRP = {7: 32, 8: 37, 9: 42, 10: 47, 11: 52, 12: 57, 13: 62, 14: 67, 15: 72, 16: 77}   # Census code -> midpoint
# Paper 1 (p1_bia/budget_impact_5yr.csv): 5-yr payer saving per eligible adult, universal vs current practice
SAVE_5Y = {"30-64": 11.997456, "65-79": 49.577460}
# Paper 1 (outputs/subgroups.csv): lifetime kidney failures averted per 100,000, universal vs current practice
KF_AVERTED = {"dm": 201.73808612844306, "htn_nodm": 260.9362614047461, "neither": 223.8929036324141}
KF_BANDS = [(20, 59), (60, 69), (70, 79), (80, 120)]


def load_census(path):
    c = pd.read_csv(path, encoding="latin-1", dtype={"STATE": str, "COUNTY": str})
    c = c[(c.SUMLEV == 50) & (c.YEAR == 6)].copy()          # July 1, 2024
    c["fips"] = c.STATE + c.COUNTY
    rows = []
    for sex, sfx in ((0, "MALE"), (1, "FEMALE")):
        other = c[f"TOT_{sfx}"] - c[f"NHWA_{sfx}"] - c[f"NHBA_{sfx}"] - c[f"H_{sfx}"]
        for race, v in (("White", c[f"NHWA_{sfx}"]), ("Black", c[f"NHBA_{sfx}"]), ("Hispanic", c[f"H_{sfx}"]), ("Other", other)):
            rows.append(pd.DataFrame({"fips": c.fips, "state": c.STNAME, "county": c.CTYNAME, "agegrp": c.AGEGRP,
                                      "female": sex, "race4": race, "pop": v}))
    return pd.concat(rows, ignore_index=True)


def cell_frame():
    return pd.DataFrame([(g, a, f, r) for g, a in AGEGRP.items() for f in (0, 1) for r in NM.RACES],
                        columns=["agegrp", "age", "female", "race4"])


def solve_offset(P, base_logit, target, iters=30):
    """Per-county log-odds shift d so that sum_k P[c,k] expit(base[k]+d[c]) / sum_k P[c,k] = target[c]."""
    d = np.zeros(P.shape[0]); tot = P.sum(1)
    for _ in range(iters):
        s = expit(base_logit[None, :] + d[:, None])
        f = (P * s).sum(1) / tot - target
        g = (P * s * (1 - s)).sum(1) / tot
        d -= f / np.maximum(g, 1e-9)
    return d


class Atlas:
    def __init__(self, census, places, cohort_p1, cohort_p2):
        self.cells = cell_frame()
        cen = census[census.agegrp.isin(AGEGRP)]
        piv = cen.pivot_table(index="fips", columns=["agegrp", "female", "race4"], values="pop", aggfunc="sum")
        piv = piv.reindex(columns=pd.MultiIndex.from_frame(self.cells[["agegrp", "female", "race4"]])).fillna(0)
        self.fips = piv.index.to_numpy()
        self.P = np.clip(piv.to_numpy(float), 0, None)                         # counties x 80 cells
        meta = census.groupby("fips")[["state", "county"]].first().reindex(self.fips)
        self.meta = meta.reset_index()
        # adults 20+ by KFRE band cell (for the KFRE measure)
        cen20 = census[census.agegrp >= 5].copy()                              # 20-24 and up
        lo = (cen20.agegrp - 1) * 5
        cen20["band"] = np.select([lo < 60, lo < 70, lo < 80], [0, 1, 2], 3)
        k = cen20.pivot_table(index="fips", columns=["band", "female", "race4"], values="pop", aggfunc="sum").reindex(self.fips)
        self.kcols = k.columns
        self.K = k.fillna(0).to_numpy(float)
        # PLACES local excess
        pl = places.copy(); pl["fips"] = pl.CountyFIPS.astype(str).str.zfill(5)
        pl = pl.set_index("fips").reindex(self.fips)
        self.pl_dm = pl.DIABETES_CrudePrev.to_numpy(float) / 100
        self.pl_htn = pl.BPHIGH_CrudePrev.to_numpy(float) / 100
        self.has_places = ~np.isnan(self.pl_dm)
        self.d1 = NM.load_p1(cohort_p1)
        p2 = pd.read_csv(cohort_p2)
        p2["race4"] = NM.race4(p2.race_grp)
        p2["band"] = np.select([p2.age < 60, p2.age < 70, p2.age < 80], [0, 1, 2], 3)
        p2["stratum"], p2["psu"] = p2.SDMVSTRA, p2.SDMVPSU
        self.d2 = p2

    def run(self, d1, d2):
        """One full estimate from a (possibly resampled) pair of cohorts. Returns county-level DataFrame."""
        M = NM.fit_all(d1)
        pr = NM.predict_cells(M, self.cells)
        # NHANES coverage of the Census population by age group and sex: the Paper 1 file holds adults without
        # ASCVD who completed the exam and labs, so its weights sum to fewer people than the Census counts.
        # Scaling each cell by (NHANES weighted count / Census national count) keeps county totals on the same
        # footing as Paper 1 (124.6 million eligible adults nationally).
        ag = (d1.age // 5 + 1).astype(int)
        nh = d1.groupby([ag, d1.female]).wt.sum()
        cen = pd.Series(self.P.sum(0), index=pd.MultiIndex.from_frame(self.cells[["agegrp", "female"]])).groupby(level=[0, 1]).sum()
        cov = (nh.reindex(cen.index).fillna(0) / cen).to_numpy()
        covk = pd.Series(cov, index=cen.index).reindex(pd.MultiIndex.from_frame(self.cells[["agegrp", "female"]])).to_numpy()
        P = self.P * covk[None, :]
        E = P * pr.p_elig.to_numpy()[None, :]                                      # eligible adults per cell
        Etot = E.sum(1)
        # demographic-only diabetes and hypertension shares among the eligible
        bdm = logit(pr.p_dm.to_numpy())
        dm0 = (E * expit(bdm)).sum(1) / Etot
        # PLACES excess on the log-odds scale (cross-county, population-weighted)
        def excess(pl, m0):
            ok = self.has_places & np.isfinite(pl) & (Etot > 0)
            if not ok.any():                                                     # demographics-only run
                return np.zeros(len(pl))
            x, y, w = logit(m0[ok]), logit(pl[ok]), Etot[ok]
            X = np.column_stack([np.ones_like(x), x]); W = np.sqrt(w)
            b = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)[0]
            r = np.zeros(len(pl)); r[ok] = y - X @ b
            r[ok] -= np.average(r[ok], weights=w)                                 # centre: national total unchanged
            return r
        dm_t = expit(logit(dm0) + excess(self.pl_dm, dm0))
        d_dm = solve_offset(E, bdm, dm_t)
        pdm = expit(bdm[None, :] + d_dm[:, None])                                 # county x cell
        # hypertension given diabetes, shifted jointly
        bh0, bh1 = logit(pr.p_htn_dm0.to_numpy()), logit(pr.p_htn_dm1.to_numpy())
        htn0 = (E * ((1 - pdm) * expit(bh0) + pdm * expit(bh1))).sum(1) / Etot
        htn_t = expit(logit(htn0) + excess(self.pl_htn, htn0))
        d_h = np.zeros(len(Etot))
        for _ in range(30):
            s0, s1 = expit(bh0[None] + d_h[:, None]), expit(bh1[None] + d_h[:, None])
            f = (E * ((1 - pdm) * s0 + pdm * s1)).sum(1) / Etot - htn_t
            g = (E * ((1 - pdm) * s0 * (1 - s0) + pdm * s1 * (1 - s1))).sum(1) / Etot
            d_h -= f / np.maximum(g, 1e-9)
        ph0, ph1 = expit(bh0[None] + d_h[:, None]), expit(bh1[None] + d_h[:, None])
        S = {"00": (1 - pdm) * (1 - ph0), "01": (1 - pdm) * ph0, "10": pdm * (1 - ph1), "11": pdm * ph1}
        out = {"eligible": Etot}
        for k in ("albuminuria", "tier_change", "tier_up"):
            out[k] = sum((E * S[s] * pr[f"{k}_{s}"].to_numpy()[None]).sum(1) for s in S)
        out["alb_nodm"] = sum((E * S[s] * pr[f"albuminuria_{s}"].to_numpy()[None]).sum(1) for s in ("00", "01"))
        out["dm"] = (E * pdm).sum(1)
        out["at_risk"] = (E * (1 - S["00"])).sum(1)
        old = self.cells.age.to_numpy() >= 65
        out["elig_65_79"] = E[:, old].sum(1)
        out["save_5y"] = (Etot - out["elig_65_79"]) * SAVE_5Y["30-64"] + out["elig_65_79"] * SAVE_5Y["65-79"]
        out["kf_averted"] = ((E * (S["10"] + S["11"])).sum(1) * KF_AVERTED["dm"]
                             + (E * S["01"]).sum(1) * KF_AVERTED["htn_nodm"]
                             + (E * S["00"]).sum(1) * KF_AVERTED["neither"]) / 1e5
        # KFRE >= 3% among adults 20+ with CKD G3-4: Paper 2 weighted count per head of 2024 national population
        nat = pd.Series(self.K.sum(0), index=self.kcols)
        num = d2[d2.kfre5 >= 0.03].groupby(["band", "female", "race4"]).wt.sum().reindex(self.kcols).fillna(0)
        rate = (num / nat.replace(0, np.nan)).fillna(0).to_numpy()
        out["kfre3"] = self.K @ rate
        out["adults20"] = self.K.sum(1)
        return pd.DataFrame(out, index=self.fips)


def summarise(point, boots, keys):
    """Point estimate plus 2.5th/97.5th bootstrap percentiles for counts and selected rates."""
    res = point.copy()
    B = np.stack([b[keys].to_numpy() for b in boots])                        # B x units x keys
    lo, hi = np.percentile(B, 2.5, axis=0), np.percentile(B, 97.5, axis=0)
    for j, k in enumerate(keys):
        res[k + "_lo"], res[k + "_hi"] = lo[:, j], hi[:, j]
    return res


def add_rates(df):
    df = df.copy()
    df["pct_albuminuria"] = 100 * df.albuminuria / df.eligible
    df["pct_alb_nodm"] = 100 * df.alb_nodm / df.albuminuria
    df["pct_tier_change"] = 100 * df.tier_change / df.eligible
    df["pct_at_risk"] = 100 * df.at_risk / df.eligible
    df["kfre3_per1000"] = 1000 * df.kfre3 / df.adults20
    df["save_per_adult"] = df.save_5y / df.eligible
    df["kf_averted_per100k"] = 1e5 * df.kf_averted / df.eligible
    return df


if __name__ == "__main__":
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data"); ap.add_argument("--cohorts", default="../data")
    ap.add_argument("--out", default="../outputs"); ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    t = time.time()
    A = Atlas(load_census(f"{a.data}/cc-est2024-alldata.csv"),
              pd.read_csv(f"{a.data}/places_county_2025.csv", dtype={"CountyFIPS": str}),
              f"{a.cohorts}/cohort_p1_2017_2023.csv", f"{a.cohorts}/cohort_ckd_2011_2023.csv")
    point = A.run(A.d1, A.d2)
    rng = np.random.default_rng(20261220)
    boots = [A.run(NM.psu_bootstrap(A.d1, rng), NM.psu_bootstrap(A.d2, rng)) for _ in range(a.boot)]
    keys = ["eligible", "albuminuria", "alb_nodm", "tier_change", "at_risk", "kfre3", "save_5y", "kf_averted"]
    # county
    rate_b = [add_rates(b) for b in boots]
    cty = summarise(add_rates(point), rate_b, keys + ["pct_albuminuria", "pct_tier_change", "kfre3_per1000"])
    cty = A.meta.set_index("fips").join(cty)
    cty["places_adjusted"] = A.has_places
    cty.index.name = "fips"
    cty.to_csv(f"{a.out}/county_estimates.csv")
    # state (sum of counties, each bootstrap summed the same way)
    st_of = A.meta.set_index("fips").state
    agg = lambda df: df.groupby(st_of.reindex(df.index).to_numpy()).sum()
    st_b = [add_rates(agg(b)) for b in boots]
    st = summarise(add_rates(agg(point)), st_b, keys + ["pct_albuminuria", "pct_tier_change", "kfre3_per1000"])
    st.index.name = "state"
    st.to_csv(f"{a.out}/state_estimates.csv")
    us = add_rates(point.sum().to_frame().T)
    us_b = [add_rates(b.sum().to_frame().T) for b in boots]
    us = summarise(us, us_b, keys)
    us.to_csv(f"{a.out}/national_estimates.csv", index=False)
    print("done in %.0f s; counties %d" % (time.time() - t, len(cty)))
