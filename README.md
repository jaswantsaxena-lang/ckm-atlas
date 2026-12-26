# CKM Atlas v1.0.0

County and state estimates of albuminuria, PREVENT heart-risk tier changes with urine albumin testing, kidney-failure risk, and the 5-year payer savings of universal urine albumin-to-creatinine ratio (UACR) testing, for every US county.

Author: Jaswant Narendra Saxena, MBA, MAM (ORCID 0009-0001-1721-0501). License: MIT (code); the data files keep their sources' terms (US federal public domain for NHANES, CDC PLACES and Census files).

Archive and citation: Saxena JN. CKM Atlas v1.0.0. Zenodo; 2026. https://doi.org/10.5281/zenodo.25669350

Website: the `docs/` folder is the complete static website, served by GitHub Pages at https://jaswantsaxena-lang.github.io/ckm-atlas/.

## What is estimated

For adults aged 30-79 without atherosclerotic cardiovascular disease who are not on lipid-lowering therapy (eligible for a PREVENT statin check):

| Measure | Field |
|---|---|
| Eligible adults | `eligible` |
| Adults with albuminuria (UACR >= 30 mg/g) | `albuminuria`, `pct_albuminuria` |
| Share of albuminuria in adults without diabetes | `pct_alb_nodm` |
| 2026 PREVENT 10-year ASCVD risk tier changes when UACR is added (tiers <3%, 3-<5%, 5-<10%, >=10%) | `tier_change`, `pct_tier_change` |
| Adults with diabetes or hypertension | `at_risk`, `pct_at_risk` |
| 5-year payer savings of universal UACR testing vs current practice | `save_5y`, `save_per_adult` |
| Lifetime kidney failures averted by universal testing | `kf_averted` |

And for adults aged 20+: CKD G3-4 (eGFR 15-59) with a 5-year Kidney Failure Risk Equation risk >= 3% (`kfre3`, `kfre3_per1000`).

`_lo` and `_hi` columns are 2.5th and 97.5th percentiles over 200 bootstrap resamples of NHANES primary sampling units within strata. `places_adjusted` is false for Kentucky and Pennsylvania counties, which have no CDC PLACES 2025 diabetes or blood pressure values.

## Method in brief

Synthetic small-area estimation (`code/build_atlas.py`):

1. Census Vintage 2024 county population (July 1, 2024) by 5-year age group, sex and race/ethnicity (non-Hispanic White, non-Hispanic Black, Hispanic, other).
2. Survey-weighted logistic models fitted to NHANES 2017-March 2020 and August 2021-August 2023 (`code/nhanes_models.py`) predict eligibility, diabetes, hypertension (treated or systolic >= 130 mm Hg), and, given diabetes and hypertension, albuminuria and tier change. Each age-sex cell is scaled by the ratio of NHANES weighted to Census national counts so totals match the NHANES-represented population.
3. Each county's CDC PLACES 2025 diabetes and high blood pressure prevalence, beyond what its demography predicts (population-weighted cross-county regression on the log-odds scale, residual centred), shifts the county's diabetes and hypertension log-odds by the same amount.
4. KFRE >= 3%: weighted counts from NHANES 2011-2023 (age band x sex x race/ethnicity) per head of the 2024 national population, applied to county populations.
5. Savings and kidney failures averted: per-adult values from the UACR-at-PREVENT cost-effectiveness microsimulation (doi:10.5281/zenodo.25137893): $11.997 per eligible adult aged 30-64 and $49.577 aged 65-79 over 5 years; 201.7, 260.9 and 223.9 lifetime kidney failures averted per 100,000 for adults with diabetes, hypertension without diabetes, and neither.

Validation (`outputs/validation_table.csv`): national totals reproduce NHANES and the source studies within 2.1%; modelled county diabetes share correlates with PLACES diabetes at r = 0.98.

Limits: counties differ only through demography and the PLACES diabetes and blood pressure adjustment. Local testing rates, care quality and other risk factors are not modelled. Intervals reflect NHANES sampling only. The 2017 county map boundaries lack Connecticut's planning regions and two Alaska areas (02063, 02066); their estimates are in the CSV files.

## Files

- `code/nhanes_models.py`, `code/build_atlas.py`, `code/validate_and_export.py`
- `data/cohort_p1_2017_2023.csv` (NHANES analytic file, adults 30-79 without ASCVD), `data/cohort_ckd_2011_2023.csv` (NHANES adults with eGFR 15-59 and UACR, with KFRE)
- `data/places_county_2025.csv` (CDC PLACES County Data, GIS-friendly format, 2025 release; data.cdc.gov dataset i46a-9kgh)
- `data/cc-est2024-alldata.csv` (Census Bureau county population by characteristics, Vintage 2024; 89 MB, so not stored on GitHub: download it from https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/counties/asrh/cc-est2024-alldata.csv into `data/`, or take it from the Zenodo archive)
- `data/counties-10m.json` (us-atlas 3.0.1 county boundaries)
- `outputs/county_estimates.csv`, `outputs/state_estimates.csv`, `outputs/national_estimates.csv`, `outputs/validation_table.csv`
- `docs/` (website: `index.html` plus `data/`)

## Reproduce

Python 3.10+ with numpy, pandas, scipy and scikit-learn.

```
cd code
python build_atlas.py --boot 200        # about 2 minutes; writes ../outputs
python validate_and_export.py           # validation table and docs/data/atlas.json
```

## Cite

Saxena JN. CKM Atlas: county estimates of albuminuria, kidney-failure risk and the value of urine albumin testing in US adults (version 1.0.0) [software and data]. Zenodo; 2026.
