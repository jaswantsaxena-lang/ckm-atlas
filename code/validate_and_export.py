"""CKM Atlas, step 3: validation table and website data file."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import nhanes_models as NM, build_atlas as BA

DATA, OUT, SITE = "../data", "../outputs", "../docs/data"
A = BA.Atlas(BA.load_census(f"{DATA}/cc-est2024-alldata.csv"),
             pd.read_csv(f"{DATA}/places_county_2025.csv", dtype={"CountyFIPS": str}),
             f"{DATA}/cohort_p1_2017_2023.csv", f"{DATA}/cohort_ckd_2011_2023.csv")
pt = BA.add_rates(A.run(A.d1, A.d2))
keep = A.has_places.copy(); A.has_places[:] = False
demo = BA.add_rates(A.run(A.d1, A.d2)); A.has_places[:] = keep

e = A.d1[A.d1.elig == 1]; w = e.wt
p2 = A.d2
rows = []
def add(check, atlas, ref, note):
    rows.append({"check": check, "atlas": atlas, "reference": ref,
                 "difference_pct": None if ref in (None, 0) else 100 * (atlas - ref) / ref, "note": note})
tot = pt.sum(numeric_only=True)
add("Eligible adults 30-79 (millions)", tot.eligible / 1e6, w.sum() / 1e6, "NHANES 2017-2023, no ASCVD, no lipid therapy (Paper 1)")
add("Adults with albuminuria (millions)", tot.albuminuria / 1e6, (w * e.albuminuria).sum() / 1e6, "NHANES observed, same population")
add("PREVENT tier changes with UACR (millions)", tot.tier_change / 1e6, (w * e.tier_change).sum() / 1e6, "NHANES observed, same population")
add("Albuminuria without diabetes (% of albuminuria)", 100 * tot.alb_nodm / tot.albuminuria,
    100 * (w * e.albuminuria * (1 - e.dm)).sum() / (w * e.albuminuria).sum(), "NHANES observed")
add("CKD G3-4 with 5-yr KFRE >=3% (millions)", tot.kfre3 / 1e6, p2.loc[p2.kfre5 >= 0.03, "wt"].sum() / 1e6, "NHANES 2011-2023 (Paper 2)")
add("5-year payer savings ($ billions)", tot.save_5y / 1e9, 2.13214, "Paper 1 budget impact: -$2.13 billion nationally")
dm_share = 100 * pt.dm / pt.eligible
ok = A.has_places
r = np.corrcoef(dm_share[ok], 100 * A.pl_dm[ok])[0, 1]
add("County diabetes share vs CDC PLACES diabetes (Pearson r)", r, None, "Modelled share among eligible 30-79 vs PLACES adults 18+; checks the local adjustment")
rh = np.corrcoef((100 * (pt.at_risk / pt.eligible))[ok], 100 * A.pl_htn[ok])[0, 1]
add("County diabetes-or-hypertension share vs PLACES high BP (Pearson r)", rh, None, "Checks the hypertension adjustment")
chg = (pt.pct_albuminuria - demo.pct_albuminuria).abs()
add("Median absolute change in county albuminuria % from local adjustment", chg[ok].median(), None,
    "PLACES-adjusted vs demographics-only; 90th percentile %.2f points" % chg[ok].quantile(0.9))
add("Counties without CDC PLACES values (demographics only)", float((~ok).sum()), None, "Kentucky and Pennsylvania")
cty = pd.read_csv(f"{OUT}/county_estimates.csv", dtype={"fips": str})
wid = cty.pct_albuminuria_hi - cty.pct_albuminuria_lo
add("Median 95% interval width, county albuminuria % (points)", wid.median(), None, "NHANES sampling only")
val = pd.DataFrame(rows)
val.to_csv(f"{OUT}/validation_table.csv", index=False)
print(val.round(3).to_string())

# ---- website data
topo = json.load(open(f"{DATA}/counties-10m.json"))
topo_ids = {g["id"] for g in topo["objects"]["counties"]["geometries"]}
missing_map = sorted(set(cty.fips) - topo_ids)
print("estimate counties not on the 2017 map:", len(missing_map), missing_map[:12])
st = pd.read_csv(f"{OUT}/state_estimates.csv")
nat = pd.read_csv(f"{OUT}/national_estimates.csv").iloc[0]
cen = pd.read_csv(f"{DATA}/cc-est2024-alldata.csv", encoding="latin-1", usecols=["SUMLEV", "STATE", "STNAME"], dtype={"STATE": str})
state_fips = dict(cen[["STATE", "STNAME"]].drop_duplicates().values)
ABBR = {"Alabama":"AL","Alaska":"AK","Arizona":"AZ","Arkansas":"AR","California":"CA","Colorado":"CO","Connecticut":"CT","Delaware":"DE",
 "District of Columbia":"DC","Florida":"FL","Georgia":"GA","Hawaii":"HI","Idaho":"ID","Illinois":"IL","Indiana":"IN","Iowa":"IA","Kansas":"KS",
 "Kentucky":"KY","Louisiana":"LA","Maine":"ME","Maryland":"MD","Massachusetts":"MA","Michigan":"MI","Minnesota":"MN","Mississippi":"MS",
 "Missouri":"MO","Montana":"MT","Nebraska":"NE","Nevada":"NV","New Hampshire":"NH","New Jersey":"NJ","New Mexico":"NM","New York":"NY",
 "North Carolina":"NC","North Dakota":"ND","Ohio":"OH","Oklahoma":"OK","Oregon":"OR","Pennsylvania":"PA","Rhode Island":"RI",
 "South Carolina":"SC","South Dakota":"SD","Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT","Virginia":"VA","Washington":"WA",
 "West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY"}
fields = ["name", "state", "state_abbr", "eligible", "albuminuria", "pct_albuminuria", "pct_albuminuria_lo", "pct_albuminuria_hi",
          "pct_alb_nodm", "tier_change", "pct_tier_change", "pct_tier_change_lo", "pct_tier_change_hi", "kfre3", "kfre3_per1000",
          "kfre3_per1000_lo", "kfre3_per1000_hi", "save_5y", "save_5y_lo", "save_5y_hi", "save_per_adult", "kf_averted",
          "kf_averted_lo", "kf_averted_hi", "pct_at_risk", "places_adjusted"]
def rnd(v):
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, str): return v
    v = float(v); return round(v, 2) if abs(v) < 1000 else round(v)
counties = {}
for _, rw in cty.iterrows():
    d = rw.to_dict(); d["name"], d["state_abbr"] = rw.county, ABBR.get(rw.state, "")
    counties[rw.fips] = [rnd(d[f]) for f in fields]
states = {}
for _, rw in st.iterrows():
    d = rw.to_dict(); d["name"], d["state_abbr"], d["places_adjusted"] = rw.state, ABBR.get(rw.state, ""), rw.state not in ("Kentucky", "Pennsylvania")
    states[rw.state] = [rnd(d[f]) for f in fields]
natd = {k: float(nat[k]) for k in ["eligible", "albuminuria", "pct_albuminuria", "tier_change", "kfre3", "save_5y"]}
json.dump({"fields": fields, "counties": counties, "states": states, "state_fips": state_fips, "national": natd,
           "built": "2026-12-20"}, open(f"{SITE}/atlas.json", "w"), separators=(",", ":"))
print("atlas.json written:", len(counties), "counties,", len(states), "states")
