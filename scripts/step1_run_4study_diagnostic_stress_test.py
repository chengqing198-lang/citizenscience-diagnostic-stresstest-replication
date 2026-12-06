"""Four-study diagnostic stress test. Run this file with Python 3.10+.

Dependencies: numpy >= 1.22, pandas, scipy, statsmodels >= 0.14, pyarrow, pyreadr,
threadpoolctl. The NB2 solver uses a statsmodels GLM with jointly updated county
offsets and slopes, avoiding a dense matrix of county indicators.
All inputs are read locally. Importing this module does not open data or run models.
Results are staged under 04_results_tables and published after all studies finish.
Proportions are on [0,1] unless the field name explicitly indicates percent.
"""
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import linalg, sparse, special, stats


SEED = 20261206
CACHE = Path(os.environ.get("CS_STRESSTEST_DATA_DIR", str(Path(__file__).resolve().parents[1] / "raw_data")))
OUT = Path(__file__).resolve().parents[1] / "04_results_tables"
T1 = CACHE / "t1_zhang2026_science" / "DATA"
T2 = CACHE / "t2_estien2024_pnas"
T3 = CACHE / "t3_schrimpf2021_sciadv"
T4 = CACHE / "t4_mandeville2023_cee"
CITIES = ("Los Angeles", "San Diego", "San Francisco", "Oakland")
CTRL = "Temp Wind Pop Carbon Water Green Farm Grass".split()
EFFORT = {"Baseline": ["Duration"], "Effort-Adjusted": ["ln_BT", "ln_BN"],
          "Quadratic Effort": ["ln_BT", "ln_BN", "ln_BT2", "ln_BN2"]}
LINEAR = tuple(EFFORT)[:2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def log_positive(x):
    return np.log(x.where(x > 0))


def frame(records):
    return pd.DataFrame.from_records(records)


def concentration(values):
    """Gini and top shares from the piecewise-linear empirical Lorenz curve."""
    x = np.sort(np.asarray(values, dtype=float))
    require(np.isfinite(x).all() and (x >= 0).all(), "Invalid concentration counts")
    total = x.sum()
    if not len(x) or total == 0:
        return dict(gini=np.nan, top01=np.nan, top05=np.nan)
    shares = np.r_[0., x.cumsum() / total]
    n = len(x)
    return dict(gini=1 - (2 * shares[1:-1].sum() + 1) / n,
                top01=1 - np.interp(.99 * n, np.arange(n + 1), shares),
                top05=1 - np.interp(.95 * n, np.arange(n + 1), shares))


def stata_limits(x):
    # Stata's default _pctile averages adjacent order statistics at integer N*p.
    return np.quantile(x.dropna(), [.01, .99], method="averaged_inverted_cdf")


def read_panel():
    files = {f.stem: f for f in sorted(T1.rglob("*.dta"))}

    def read(name, columns):
        return pd.read_stata(files[name], columns=columns, convert_dates=False,
                             convert_categoricals=False)

    month = ["id", "year"]
    annual = ["id", "YEAR"]
    d = read("Bird", month + ["YEAR", "省", "市", "ShannonBD", "SimpsonBD"])
    pi_names = ["PI"] + [f"PI{i}" for i in range(1, 7)]
    drops = [3, 5, 10, 20]
    drop_outcomes = [f"ShannonBD{k}" for k in drops]
    sources = [("BTN", month, ["BT", "BN"]), ("Richeven", month, ["丰富度"]),
               ("Climate", annual, ["Avt", "Wind"]), ("PD", annual, ["PD"]),
               ("air", annual, ["CO2"]), ("TD", annual, ["Water", "Green", "Farm", "Grass"]),
               ("NL", annual, ["Nightlight"]), ("IC", annual, ["ICtotal"]),
               ("sunshine", annual, ["sun"]), ("CCPU", ["市", "YEAR"], ["CCPU"])]
    sources += [(name, annual, [name]) for name in pi_names]
    sources += [(f"BirdDrop{k}", month, [y]) for k, y in zip(drops, drop_outcomes)]
    for name, keys, cols in sources:
        d = d.merge(read(name, keys + cols), on=keys, how="left",
                    validate="1:1" if keys == month else "m:1")
    d = d.rename(columns={"Avt": "Temp", "丰富度": "Richness"})
    d["PI_missing"] = d.PI.isna()
    fill = pi_names + ["ICtotal"]
    d[fill] = d[fill].fillna(0)
    d["BTN"] = (d.BT / d.BN.where(d.BN != 0)).astype("float32")
    d = d.dropna(subset="Temp Wind PD BTN CO2 Water Green Farm Grass".split()).copy()
    d["Evenness"] = (d.ShannonBD / log_positive(d.Richness).replace(0, np.nan)).astype("float32")
    d["Duration"] = np.log1p(d.BTN.astype(float)).astype("float32")
    d["Pop"] = log_positive(d.PD.astype(float)).astype("float32")
    d["Carbon"] = log_positive(d.CO2.astype(float)).astype("float32")
    for raw in ("BT", "BN"):
        d[f"ln_{raw}"] = np.log1p(d[raw].astype(float))
        d[f"ln_{raw}2"] = d[f"ln_{raw}"] ** 2
    wins = CTRL + pi_names + drop_outcomes + [
        "Duration", "ShannonBD", "SimpsonBD", "ICtotal", "Nightlight",
        "Richness", "Evenness", "sun", "CCPU"]
    raw = d.copy()  # Keep pre-winsorization values for fold-local LOPO preprocessing.
    for col in wins:
        d[col] = d[col].clip(*stata_limits(d[col]))
    d["Sun_ccpu"] = (log_positive(d.sun.astype(float)).astype("float32") /
                     d.CCPU.where(d.CCPU != 0)).astype("float32")
    d["ln_Richness"] = log_positive(d.Richness.astype(float))
    d["ln_NL"] = np.log1p(d.Nightlight.clip(lower=0))
    county_year = d[annual + ["PI"]].drop_duplicates()
    for lag in (1, 2):
        future = county_year.rename(columns={"PI": f"PI_lead{lag}"}).copy()
        future["YEAR"] -= lag
        d = d.merge(future, on=annual, how="left", validate="m:1")
    return d, raw


def group_sum(x, group):
    return np.column_stack([np.bincount(group, weights=v) for v in x.T])


def absorb(x, county, month):
    """Eliminate counties, solve the small month normal equations, project once."""
    sizes = np.bincount(county)
    incidence = sparse.csr_matrix((np.ones(len(x)), (county, month)))
    shares = incidence.multiply(1. / sizes[:, None]).tocsr()
    within = x - (group_sum(x, county) / sizes[:, None])[county]
    gram = np.diag(np.bincount(month)) - (incidence.T @ shares).toarray()
    inv, rank = linalg.pinvh(gram, return_rank=True)
    effects = inv @ group_sum(within, month)
    return within - effects[month] + (shares @ effects)[county], rank


def twfe(d, outcome, treatment, controls, iv=False):
    cols = [outcome, treatment, *controls] + (["Sun_ccpu"] if iv else [])
    s = d[["id", "year", *cols]].replace([np.inf, -np.inf], np.nan).dropna()
    while len(s):
        g, t = (pd.factorize(s[c])[0] for c in ("id", "year"))
        keep = (np.bincount(g)[g] > 1) & (np.bincount(t)[t] > 1)
        if iv or keep.all():  # CODE.do explicitly keeps singletons in its IV block.
            break
        s = s.loc[keep]
    require(len(s) > 0, f"Empty TWFE sample for {outcome} on {treatment}")
    orig = s[cols].to_numpy(dtype=float)
    a, rank_month = absorb(orig, g, t)
    y, x = a[:, 0], a[:, 1:2 + len(controls)]
    # E.g., ln_BN is exactly absorbed in the one-observer stratum.
    alive = np.linalg.norm(x, axis=0) > 1e-10 * np.maximum(
        np.linalg.norm(orig[:, 1:1 + x.shape[1]], axis=0), 1)
    require(alive[0], f"Absorbed treatment {treatment}")
    omitted = [name for name, ok in zip([treatment, *controls], alive) if not ok]
    x = x[:, alive]
    n, k = x.shape
    clusters = len(np.bincount(g))

    def regress(response, design, fitted_x=None, iv_stage=False):
        # For IV the score uses projected X and the structural second-stage residual.
        proj = design if fitted_x is None else fitted_x
        q, r = linalg.qr(proj, mode="economic")
        require(np.linalg.matrix_rank(r) == k, f"Unidentified {outcome} on {treatment}")
        b = linalg.solve_triangular(r, q.T @ response)
        residual = response - design @ b
        scores = group_sum(q * residual[:, None], g)
        influence = linalg.solve_triangular(r, scores.T)
        dof = n - k - rank_month - int(not iv_stage)
        scale = clusters / (clusters - 1) * (n - 1) / dof
        se = np.sqrt(scale * np.sum(influence[0] ** 2))
        z = b[0] / se
        return dict(beta=b[0], se=se, t=z, p=2 * stats.t.sf(abs(z), clusters - 1),
                    within_R2=1 - residual @ residual / (response @ response)), b

    first = {}
    fitted = None
    if iv:
        z = np.column_stack((a[:, -1], x[:, 1:]))
        stage, coefficients = regress(x[:, 0], z)
        first = {f"first_stage_{k}": stage[k] for k in ("beta", "se", "t", "p")}
        first["first_stage_F"] = stage["t"] ** 2
        fitted = np.column_stack((z @ coefficients, x[:, 1:]))
    result, _ = regress(y, x, fitted, iv_stage=iv)
    return dict(**result, **first, N=n, counties=clusters, year_months=t.max() + 1,
                omitted_absorbed=",".join(omitted))


def province_flags(d):
    return ((d.BN <= 3).mean() > .40, d.PI_missing.mean() > .10)


def province_oof(d):
    """Pilot's ridge(alpha=10) on new provinces; fit all cutoffs/scales on train."""
    cols = ["PI", *CTRL, "Duration", *EFFORT["Quadratic Effort"]]
    s = d.dropna(subset=["省", "ShannonBD", *cols])
    folds = []
    rng = np.random.default_rng(SEED)
    for province, held in s.groupby("省", sort=True):
        tr = s.loc[s["省"] != province].copy()
        te = held.copy()
        for col in ["PI", *CTRL, "Duration", "ShannonBD"]:
            bounds = stata_limits(tr[col])
            tr[col] = tr[col].clip(*bounds)
            te[col] = te[col].clip(*bounds)
        y = tr.ShannonBD.to_numpy(float)
        rmse = []
        for spec in ("Baseline", "Quadratic Effort"):
            predictors = ["PI", *CTRL, *EFFORT[spec]]
            x = tr[predictors].to_numpy(float)
            mean, sd = x.mean(axis=0), x.std(axis=0)
            sd[sd < 1e-8] = 1
            x = (x - mean) / sd
            b = linalg.solve(x.T @ x + 10 * np.eye(len(sd)), x.T @ (y - y.mean()),
                             assume_a="pos")
            pred = y.mean() + ((te[predictors].to_numpy(float) - mean) / sd) @ b
            rmse.append(np.sqrt(np.mean((te.ShannonBD - pred) ** 2)))
        shuffled = te.assign(ShannonBD=rng.permutation(te.ShannonBD))
        folds.append(dict(analysis="LOPO_fold", province=province, N=len(te),
                          rmse_baseline=rmse[0], rmse_adjusted=rmse[1], gain=rmse[0]-rmse[1],
                          label_flip_drift=int(province_flags(te) != province_flags(shuffled))))
    require(len(folds) == 31, "Expected 31 held-out provinces")
    gains = np.array([f["gain"] for f in folds])
    lo, hi = np.quantile(np.random.default_rng(SEED).choice(
        gains, (10_000, len(gains))).mean(axis=1), [.025, .975])
    summary = dict(analysis="LOPO_summary", provinces=len(folds), gain=gains.mean(),
                   ci_low=lo, ci_high=hi, wins=(gains > 1e-12).sum(),
                   ties=(abs(gains) <= 1e-12).sum(), losses=(gains < -1e-12).sum(),
                   label_flip_drift=sum(f["label_flip_drift"] for f in folds))
    require(summary["label_flip_drift"] == 0, "Province diagnostic changed under label permutation")
    return folds + [summary]


def study1():
    d, raw = read_panel()
    main, safe = [], []

    def fits(target, label, sample, outcome="ShannonBD", treatment="PI", specs=LINEAR,
             extra=(), iv=False):
        for spec in specs:
            controls = CTRL + EFFORT.get(spec, []) + list(extra)
            result = twfe(sample, outcome, treatment, controls, iv)
            target.append(dict(analysis=label, outcome=outcome, exposure=treatment,
                               specification=spec, controls=" ".join(controls), **result))

    for y in ("ShannonBD", "SimpsonBD", "ln_Richness", "Evenness", "ICtotal"):
        fits(main, "main", d, y, specs=EFFORT)
    fits(main, "capacity_as_exposure", d, treatment="ICtotal", specs=EFFORT)
    for i in range(1, 7):
        fits(main, "alternative_index", d, treatment=f"PI{i}")
    fits(main, "IV_Sun_ccpu", d, iv=True)
    for y in EFFORT["Effort-Adjusted"]:
        fits(main, "direct_effort", d, y, specs=["No effort controls"])
    fits(main, "observed_PI_only", d.loc[~d.PI_missing])
    for lo, hi in [(2014, 2019), (2020, 2023)]:
        fits(main, f"{lo}-{hi}", d.loc[d.YEAR.between(lo, hi)])
    for k in (1, 2):
        fits(main, "calendar_lead", d, treatment=f"PI_lead{k}")
    fits(main, "nighttime_light", d, extra=["ln_NL"])
    for k in (3, 5, 10, 20):
        fits(safe, f"BirdDrop{k}", d, f"ShannonBD{k}")
    for label, lo, hi in [("BN==1", 1, 1), ("BN2-3", 2, 3), ("BN4-5", 4, 5),
                          ("BN6-9", 6, 9), ("BN>=10", 10, np.inf), ("BN>=20", 20, np.inf)]:
        fits(safe, label, d.loc[d.BN.between(lo, hi)])
    safe.extend(province_oof(raw))
    return frame(main), frame(safe), dict(rows=len(d), counties=d.id.nunique(),
                                         imputed=d.PI_missing.mean(), sparse=(d.BN <= 3).mean())


# T2. Each assemblage starts with the same polygon frame, including genuine zeros.
def normalize_name(names):
    # The native list contains many repeated observations of the same species.
    keys = pd.Index(names.dropna().unique())
    cleaned = keys.str.replace("_", " ", regex=False).str.split().str.join(" ").str.casefold()
    return names.map(dict(zip(keys, cleaned)))


def miss_probability(n, abundance, m):
    """P(species missed) = choose(n-abundance,m)/choose(n,m), in log space."""
    possible = n - abundance >= m
    prob = np.zeros(len(abundance))
    a = abundance[possible]
    prob[possible] = np.exp(special.gammaln(n-a+1) - special.gammaln(n-a-m+1)
                            + special.gammaln(n-m+1) - special.gammaln(n+1))
    return prob.clip(0, 1)


def coverage80(counts, is_native):
    """Chao-Jost interpolation only. Return richness and native richness at the same m.

    Below n, coverage is the probability of detecting the focal individual's species
    in m draws from the other n-1 individuals. At n use bias-corrected Good-Turing.
    Interpolate richness between the adjacent integer sizes bracketing C=0.80.
    """
    n = int(counts.sum())
    if n < 2:
        return np.nan, np.nan
    a, idx, freq = np.unique(counts, return_inverse=True, return_counts=True)
    native_freq = np.bincount(idx, weights=is_native, minlength=len(a))
    f1, f2 = (int(np.sum(counts == j)) for j in (1, 2))
    numerator = (n-1) * (f1 if f2 else max(f1-1, 0))
    adj = numerator / (numerator + (2*f2 if f2 else 2))
    endpoint = 1 - f1 / n * adj
    if endpoint < .8:
        return np.nan, np.nan

    def coverage(m):
        if m == n:
            return endpoint
        return 1 - np.dot(freq * a, miss_probability(n-1, a-1, m)) / n

    lo, hi = 0, n
    while hi-lo > 1:
        mid = (lo+hi) // 2
        if coverage(mid) >= .8:
            hi = mid
        else:
            lo = mid
    low_c, high_c = coverage(lo), coverage(hi)
    w = np.clip((.8-low_c) / (high_c-low_c), 0, 1)
    seen = 1 - ((1-w)*miss_probability(n, a, lo) + w*miss_probability(n, a, hi))
    return float(freq @ seen), float(native_freq @ seen)


def rarefy(counts, native, rng, ks, coverage):
    result = {}
    n = counts.sum()
    ends = counts.cumsum()
    for k in ks:
        richness = shares = np.nan
        if n >= k:
            sums = np.zeros(2)
            for _ in range(100):
                # Sample individual positions without expanding a species-count vector.
                species = np.unique(ends.searchsorted(rng.choice(n, k, replace=False), side="right"))
                sums += (len(species), native[species].mean())
            richness, shares = sums / 100
        result[f"rare{k}"] = richness
        result[f"share{k}"] = shares
    if coverage:
        richness, natives = coverage80(counts, native)
        result.update(coverage_C80=richness, share_C80=natives/richness if richness > 0 else np.nan)
    return result


def read_polygons():
    keys = ["city", "holc_id"]
    info = pd.read_csv(T2 / "HOLC_info.csv", encoding="utf-8-sig")
    poly = info.loc[info.city.isin(CITIES) & info.holc_grade.isin(list("ABCD")),
                    ["OID_", *keys, "holc_grade"]].copy().sort_values(keys)
    require(len(poly) == 708 and not poly.duplicated(keys).any(), "Invalid HOLC polygon frame")
    for name, pattern in [("NDVI", "ZonalSt_NDVI_*.csv"), ("IMP", "ZonalSt_*_Imp.csv")]:
        z = pd.concat([pd.read_csv(f) for f in sorted(T2.glob(pattern))])
        poly = poly.merge(z.rename(columns={f"MEAN_{name}": name}),
                          on="OID_", how="left", validate="1:1")
    spp = "taxon_species_name"
    try:
        native = pd.read_csv(T2 / "California_native.csv", usecols=[spp], encoding="utf-8-sig")
    except UnicodeDecodeError:
        native = pd.read_csv(T2 / "California_native.csv", usecols=[spp], encoding="latin1")
    names = set(normalize_name(native[spp]).dropna()) - {""}
    cols = [*keys, "holc_grade", "Area_KM_squared", "iconic_taxon_name", spp]
    obs = pd.read_csv(T2 / "HOLC_iNat.csv", usecols=cols, encoding="utf-8-sig")
    obs = obs.loc[obs.city.isin(CITIES) & obs.holc_grade.isin(list("ABCD"))].copy()
    obs = obs.merge(poly[keys+["holc_grade", "OID_"]], on=keys+["holc_grade"],
                    how="left", validate="m:1")
    require(obs.OID_.notna().all(), "Observation missing from HOLC polygon frame")
    areas = obs.groupby("OID_").Area_KM_squared
    require(areas.nunique().le(1).all(), "Conflicting polygon areas")
    poly = poly.set_index("OID_")
    poly["area"] = areas.first()
    require(poly.area.gt(0).all(), "Missing or nonpositive HOLC area")
    obs["species"] = normalize_name(obs[spp]).replace("", pd.NA)
    obs["native"] = obs.species.isin(names)
    require(obs.native.any(), "No native matches after normalizing species names")
    return poly, obs


def assemblage(poly, obs, rng, ks, coverage=False):
    d = poly.copy()
    d["n_obs"] = obs.groupby("OID_").size().reindex(d.index, fill_value=0)
    abund = obs.groupby(["OID_", "species", "native"], sort=True).size().rename("count").reset_index()
    d["n_spp"] = abund.groupby("OID_").size().reindex(d.index, fill_value=0)
    rows = []
    for oid, g in abund.groupby("OID_", sort=True):
        result = rarefy(g["count"].to_numpy(int), g.native.to_numpy(bool), rng, ks, coverage)
        rows.append(dict(OID_=oid, **result))
    d = d.join(frame(rows).set_index("OID_"))
    d["obs_km2"], d["spp_km2"] = d.n_obs / d.area, d.n_spp / d.area
    d["log_area"], d["log_obs"] = log_positive(d.area), log_positive(d.n_obs)
    d["log_obs2"] = d.log_obs ** 2
    return d


HABITAT = ["NDVI", "IMP"]
AREA_EFF = ["log_area", "log_obs", "log_obs2"]


def grade_fit(d, y, controls, scale):
    """HC3 OLS; average A and D counterfactual predictions over the fitted sample."""
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant

    s = d[["holc_grade", "city", *controls]].assign(response=y).dropna()
    ans = dict(N=len(s), response_scale=scale, controls=" ".join(controls),
               n_A=int(s.holc_grade.eq("A").sum()), n_D=int(s.holc_grade.eq("D").sum()))
    if s.holc_grade.nunique() < 2 or not ans["n_A"] or not ans["n_D"]:
        return dict(**ans, status="insufficient A/D support")
    grades = pd.get_dummies(s.holc_grade, dtype=float).drop(columns="A")
    cities = pd.get_dummies(s.city, drop_first=True, dtype=float)
    x = add_constant(pd.concat([grades, cities, s[controls]], axis=1), has_constant="add")
    if np.linalg.matrix_rank(x) < x.shape[1] or len(s) <= x.shape[1]:
        return dict(**ans, status="rank deficient")
    fit = OLS(s.response, x).fit(cov_type="HC3")
    for grade in "BCD":
        for name, series in [("beta", fit.params), ("se", fit.bse), ("p", fit.pvalues)]:
            ans[f"{name}_{grade}"] = series.get(grade, np.nan)
    base = np.asarray(fit.fittedvalues - grades @ fit.params[grades.columns])
    delta = ans["beta_D"]
    inverse = {"log": np.exp, "log1p": np.expm1, "share": np.asarray}[scale]
    mean_a, mean_d = inverse(base).mean(), inverse(base+delta).mean()
    marginal_pct = 100*(mean_d/mean_a-1) if mean_a > 0 else np.nan
    # exp(beta)-1 is the contrast on (1+density) for a log1p response.
    # Also expose the back-transformed contrast on the original density scale.
    pct = marginal_pct if scale == "share" else 100*np.expm1(delta)
    return dict(**ans, R2=fit.rsquared, pct_D_vs_A=pct, pct_D_vs_A_original_scale=marginal_pct,
                percentage_point_D_vs_A=100*delta if scale == "share" else np.nan,
                adjusted_A=mean_a, adjusted_D=mean_d, status="ok")


def t2_models(d, outcome):
    share = outcome == "Native_share"
    obs = d.obs_share if share else np.log1p(d.obs_km2)
    density = d.spp_share if share else np.log1p(d.spp_km2)
    richness = d.spp_share if share else log_positive(d.n_spp)
    density_scale, scale = ("share", "share") if share else ("log1p", "log")
    specs = [("obs_density", obs, [], density_scale),
             ("spp_density", density, [], density_scale),
             ("spp_density_habitat", density, HABITAT, density_scale),
             ("area", richness, ["log_area"], scale),
             ("area_effort", richness, AREA_EFF, scale),
             ("area_effort_habitat", richness, AREA_EFF+HABITAT, scale)]
    for label, value, prop in [("rare50", "rare50", "share50"), ("rare100", "rare100", "share100"),
                               ("coverage_C80", "coverage_C80", "share_C80")]:
        y = d[prop] if share else log_positive(d[value])
        for suffix, adj in [("", []), ("_habitat", HABITAT)]:
            specs.append((label+suffix, y, adj, scale))
    rows = []
    for k, y, adj, response_scale in specs:
        response = k.removesuffix("_habitat")
        if share:
            response = {"obs_density": "native observations / total observations",
                        "spp_density": "native richness / total richness",
                        "area": "native richness / total richness",
                        "area_effort": "native richness / total richness",
                        "rare50": "mean native richness share in shared k=50 draws",
                        "rare100": "mean native richness share in shared k=100 draws",
                        "coverage_C80": "native / total expected richness at shared C80 size"}[response]
        rows.append(dict(outcome=outcome, specification=k, response=response,
                         effort_pool="native observations" if outcome == "Native" else "all observations",
                         **grade_fit(d, y, adj, response_scale)))
    return rows


def t2_audit(d, axis, group, k):
    conc = concentration(d.n_obs) if axis == "city" else {}
    specs = [("spp_density", np.log1p(d.spp_km2), [], "log1p"),
             ("area_effort", log_positive(d.n_spp), AREA_EFF, "log"),
             (f"rare{k}", log_positive(d[f"rare{k}"]), [], "log")]
    return [dict(axis=axis, group=group, specification=name, **conc, **grade_fit(d, y, adj, scale))
            for name, y, adj, scale in specs]


def study2():
    poly, obs = read_polygons()
    rng = np.random.default_rng(SEED)
    all_sp = assemblage(poly, obs, rng, (50, 100), True)
    native = assemblage(poly, obs.loc[obs.native], rng, (50, 100), True)
    all_sp["obs_share"] = native.n_obs / all_sp.n_obs.replace(0, np.nan)
    all_sp["spp_share"] = native.n_spp / all_sp.n_spp.replace(0, np.nan)
    models = (t2_models(all_sp, "All") + t2_models(native, "Native") +
              t2_models(all_sp, "Native_share"))
    audit = t2_audit(all_sp, "clade", "All", 50) + t2_audit(native, "clade", "Native_All", 50)
    verts = ["Aves", "Mammalia", "Reptilia", "Amphibia"]
    for clade in [*verts, "Insecta", "Plantae", "Native_Vertebrates"]:
        mask = (obs.native & obs.iconic_taxon_name.isin(verts + ["Actinopterygii"])) if (
            clade == "Native_Vertebrates") else obs.iconic_taxon_name.eq(clade)
        if mask.any():
            audit.extend(t2_audit(assemblage(poly, obs.loc[mask], rng, (50,)), "clade", clade, 50))
    for city in CITIES:
        audit.extend(t2_audit(all_sp.loc[all_sp.city == city], "city", city, 100))
    all_sp["native_spp"], all_sp["native_rare100"] = native.n_spp, native.rare100
    cols = "area obs_km2 spp_km2 n_spp native_spp rare100 native_rare100 coverage_C80 NDVI IMP".split()
    groups = all_sp.groupby("holc_grade")
    med = groups[cols].median().join(groups[cols].count().add_prefix("N_"))
    med["polygons"] = groups.size()
    diagnostics = dict(polygons=len(poly), eligible100=all_sp.rare100.notna().mean(),
                       eligible_C80=all_sp.coverage_C80.notna().mean(), native_names_matched=int(
                           obs.loc[obs.native, "species"].nunique()),
                       effort_ratio_D_A=med.loc["D", "obs_km2"] / med.loc["A", "obs_km2"])
    return frame(models), frame(audit), med.reset_index(), diagnostics


MODELS = ("M0_Published_NB2", "M1_ExtEffort_Phenology", "M2_Ablation_NoEffort",
          "M3_Ablation_Sparse25", "M4_Ablation_SpatialShift")
TERMS = ("pandemic:land", "pandemic:road", "pandemic:air")
CHECK_VARS = ["dist", "dur", "land", "air", "road", "day_of_year"]


def checklist_design(d):
    # Sample unique checklists once, then apply identical masks to every species.
    cols = ["checklist_id", "cty", "pandemic", *CHECK_VARS]
    chk = d[cols].drop_duplicates("checklist_id").sort_values("checklist_id").reset_index(drop=True)
    require(len(chk) == 88606 and set(chk.pandemic) == {-1, 0}, "Unexpected checklist frame")
    require(set(chk.land) == {0, 1}, "Unexpected urban/rural coding")
    one = np.ones(len(chk), dtype=bool)
    sparse25 = ~one
    rng = np.random.default_rng(SEED)
    for idx in chk.groupby(["cty", "pandemic"], sort=True, observed=True).indices.values():
        sparse25[rng.choice(idx, min(25, len(idx)), replace=False)] = True
    shifted = one.copy()
    rural = np.flatnonzero(chk.pandemic.eq(0) & chk.land.eq(1))
    shifted[np.random.default_rng(SEED).choice(rural, len(rural)//2, replace=False)] = False
    masks = [one, one, one, sparse25, shifted]
    shifts, gates = [], {}
    for model, mask in zip(MODELS, masks):
        sample = chk.loc[mask]
        pre, post = (sample.loc[sample.pandemic == p] for p in (-1, 0))
        smds = {}
        for col in CHECK_VARS:
            a, b = pre[col], post[col]
            delta = b.mean() - a.mean()
            sd = np.sqrt((a.var() + b.var()) / 2)
            smds[col] = delta / sd if sd > 0 else (0 if delta == 0 else np.inf)
            shifts.append(dict(model=model, variable=col, n_pre=len(a), n_2020=len(b),
                               mean_pre=a.mean(), mean_2020=b.mean(), difference=delta,
                               standardized_difference=smds[col],
                               welch_p=stats.ttest_ind(b, a, equal_var=False).pvalue))
        counts = sample.groupby(["cty", "pandemic"], observed=True).size()
        gates[model] = dict(effort_complete=sample[["dist", "dur"]].notna().all(axis=1).mean(),
                            effort_used=model != MODELS[2],
                            max_spatial_smd=max(abs(smds[c]) for c in ("land", "air", "road")),
                            min_per_period=int(counts.min()), median_per_period=counts.median(),
                            n_checklists=len(sample))
    # Integer checklist positions avoid repeated joins or per-species resampling.
    lookup = pd.Index(chk.checklist_id)
    d["check_pos"] = lookup.get_indexer(d.checklist_id).astype("int32")
    return masks, frame(shifts), gates


def t3_predictors(s, model):
    # Explicit numeric columns keep Patsy from materializing a dense county dummy block.
    v = {k: s[k].to_numpy(dtype=float) for k in ["pandemic", "dist", "dur", "road", "air", "land"]}
    p = v["pandemic"]
    for k in ["overlap", "delta_traf", "air", "road", "land"]:
        v["pandemic:"+k] = p * s[k].to_numpy(float)
    if model == MODELS[2]:
        del v["dist"], v["dur"]
    if model == MODELS[1]:
        doy = s.day_of_year.to_numpy(float)
        v["doy_z"] = (doy - doy.mean()) / doy.std()
        v["doy_z2"] = v["doy_z"] ** 2
        v["pandemic:doy_z"] = p * v["doy_z"]
        for k in ("dist", "dur"):
            v["log_"+k] = np.log1p(v[k])
            v[k+"2"] = v[k] ** 2
            v["pandemic:"+k] = p * v[k]
            v["pandemic:log_"+k] = p * v["log_"+k]
    return list(v), np.column_stack(list(v.values()))


def county_nb2(sample, model, alpha):
    """Fit the log-link NB2 GLM by Newton scoring with explicit county intercepts.

    The county Hessian block is diagonal. Eliminating it at each Newton step gives
    the same joint likelihood solution as C(cty), with only a small dense solve.
    Use the observed information and county score sums for the CR1 sandwich.
    """
    from statsmodels.genmod.families import NegativeBinomial
    from statsmodels.genmod.generalized_linear_model import GLM

    # A county with exclusively zero counts has an intercept MLE at minus infinity
    # and contributes zero limiting information about any slope (possible in M3).
    all_n = len(sample)
    by_county = sample.groupby("cty", observed=True, sort=False)
    s = sample.loc[by_county.y.transform("sum").gt(0)]
    g = pd.factorize(s.cty)[0]
    starts = np.flatnonzero(np.r_[True, np.diff(g) != 0])
    sizes = np.diff(np.r_[starts, len(g)])
    groups = len(starts)
    require(groups >= 2, "Too few positive-count counties")
    names, x = t3_predictors(s, model)
    y = s.y.to_numpy(float)
    # County centering and scaling are changes of basis only; undo scaling for output.
    x -= (np.add.reduceat(x, starts, axis=0) / sizes[:, None])[g]
    scale = np.sqrt(np.mean(x*x, axis=0))
    # A sparse draw can alias a nuisance interaction. Parameterize just the
    # identifiable subspace, and report which original coefficients are estimable.
    scale[scale < 1e-12] = 1.
    x /= scale
    eig, vectors = linalg.eigh(x.T @ x)
    independent = eig > eig[-1]*1e-12
    rotation = None
    estimable = np.ones(len(names), dtype=bool)
    if not independent.all():
        rotation = vectors[:, independent]
        estimable = np.linalg.norm(vectors[:, ~independent], axis=1) < 1e-8
        x = x @ rotation
    x = np.asfortranarray(x)
    county = np.log(np.add.reduceat(y, starts) / sizes)
    b = np.zeros(x.shape[1])
    glm = GLM(y, x, family=NegativeBinomial(alpha=alpha))

    def kernel(eta):
        return np.sum(y*eta - (y+1/alpha)*np.logaddexp(0, np.log(alpha)+eta))

    for iteration in range(1, 61):
        eta = glm.predict(b, offset=county[g], which="linear")
        mu = glm.family.link.inverse(eta)
        denominator = 1 + alpha*mu
        score = (y-mu) / denominator
        weight = (mu/denominator) * ((1+alpha*y)/denominator)
        wx = weight[:, None]*x
        sw = np.add.reduceat(weight, starts)
        sx = np.add.reduceat(wx, starts, axis=0)
        center = sx / sw[:, None]
        h = x.T @ wx - sx.T @ center
        sg = np.add.reduceat(score, starts)
        step = linalg.solve(h, x.T @ score - center.T @ sg, assume_a="pos")
        step_fe = sg/sw - center @ step
        direction = x @ step + step_fe[g]
        if np.max(np.abs(direction)) < 1e-7:
            break
        # NB2 log likelihood is concave. Backtracking handles large initial steps.
        length = 1.
        old = kernel(eta)
        while kernel(eta + length*direction) < old - 1e-9:
            length *= .5
            require(length > 1e-12, f"NB2 line search stalled in {model}")
        b += length * step
        county += length * step_fe
    else:
        raise ValueError(f"No NB2 convergence after 60 steps in {model}")
    grouped_score = np.add.reduceat(score[:, None]*x, starts, axis=0) - sg[:, None]*center
    influence = linalg.solve(h, grouped_score.T, assume_a="pos")
    n, k = x.shape
    cr1 = groups/(groups-1) * (n-1)/(n-k-groups)
    if rotation is not None:
        b = rotation @ b
        influence = rotation @ influence
    se = np.sqrt(cr1*np.sum(influence**2, axis=1)) / scale
    rows = {}
    for j, term in enumerate(names):
        if not estimable[j] or se[j] <= 0:
            rows[term] = dict(beta=np.nan, se=np.nan, t=np.nan, p=np.nan,
                              status="non-estimable coefficient or cluster variance")
            continue
        beta = b[j]/scale[j]
        rows[term] = dict(beta=beta, se=se[j], t=beta/se[j],
                          p=2*stats.t.sf(abs(beta/se[j]), groups-1), status="ok")
    return rows, dict(N=n, selected_N=all_n, zero_count_county_rows=all_n-n,
                      counties=groups, iterations=iteration)


def species_models(sp, s, pub, masks):
    phi = pub["reciprocal_dispersion-median"]
    require(np.isfinite(phi) and phi > 0, f"Invalid published dispersion for {sp}")
    alpha = np.clip(1/phi, .05, 50)
    # Retain exact dat_full.rds rows (34/4,391,922 exact duplicate group-checklist rows) for 1:1 fidelity to Schrimpf et al.
    require(s.groupby("cty", observed=True)[["overlap", "delta_traf"]].nunique().le(1).all().all(),
            f"Unexpected within-county variation in {sp}")
    s = s.sort_values("cty", kind="stable")
    pos = s.check_pos.to_numpy()
    result = []
    for model, mask in zip(MODELS, masks):
        selected = s if model in MODELS[:3] else s.loc[mask[pos]]
        try:
            fits, meta = county_nb2(selected, model, alpha)
        except (ValueError, linalg.LinAlgError, FloatingPointError) as exc:
            # Keep the planned denominators and make identification failures visible.
            names, _ = t3_predictors(selected, model)
            fits = {term: dict(beta=np.nan, se=np.nan, t=np.nan, p=np.nan, status=str(exc))
                    for term in names}
            meta = dict(selected_N=len(selected))
        for term, fit in fits.items():
            lo, hi = (pub.get(f"{term}-{suffix}", np.nan) for suffix in ("lower", "upper"))
            result.append(dict(sp=sp, species=pub["Species_sci"], model=model, term=term,
                               reciprocal_dispersion=phi, alpha=alpha, published=pub.get(f"{term}-median", np.nan),
                               published_low=lo, published_high=hi, published_sig=(lo > 0 or hi < 0),
                               **meta, **fit))
    return result


def t3_summary(results):
    results = results.loc[results.term.isin(TERMS)]
    keys = ["sp", "term"]
    ref = results.loc[results.model == MODELS[0], keys+["beta", "p"]].rename(
        columns={"beta": "m0_beta", "p": "m0_p"})
    d = results.merge(ref, on=keys, validate="m:1")
    rows = []
    for model, g in d.groupby("model", sort=True):
        for subset, s in [("all", g), ("published_significant", g.loc[g.published_sig]),
                          ("M0_significant", g.loc[g.m0_p < .05])]:
            valid = s.loc[s.status.eq("ok")]
            same = np.sign(valid.beta) == np.sign(valid.published)
            base_same = np.sign(valid.beta) == np.sign(valid.m0_beta)
            survival = same & valid.p.lt(.05)
            m0_survival = base_same & valid.p.lt(.05) & valid.m0_p.lt(.05)
            row = dict(model=model, subset=subset, planned=len(s), estimated=len(valid),
                       failed=len(s)-len(valid), same_sign_published=int(same.sum()),
                       same_sign_significant=int(survival.sum()),
                       same_sign_significant_fraction=survival.sum()/len(s) if len(s) else np.nan,
                       m0_significant=int((s.m0_p < .05).sum()),
                       m0_significant_surviving=int(m0_survival.sum()),
                       median_abs_shift_vs_m0=(valid.beta-valid.m0_beta).abs().median(),
                       median_relative_shift_vs_m0=((valid.beta-valid.m0_beta).abs() /
                                                     valid.m0_beta.abs().replace(0, np.nan)).median(),
                       r_published=valid.beta.corr(valid.published))
            for term in TERMS:
                part = valid.loc[valid.term.eq(term)]
                row["r_"+term.split(":")[1]] = part.beta.corr(part.published) if len(part)>1 else np.nan
            row["r_gt_090"] = len(valid) == len(s) and row["r_published"] > .90
            rows.append(row)
    return frame(rows)


def study3():
    d = pd.read_parquet(T3 / "dat_full.parquet", engine="pyarrow")
    require(len(d) == 4456007 and d.sp.nunique() == 84 and not d.isna().any().any(),
            "Unexpected raw T3 dimensions or missing data")
    # Match Schrimpf et al. Data_S4_code.R line 999: exclude NSHO and RNDU (omitted from published 82-species posteriors)
    d = d.loc[~d["sp"].isin(["NSHO", "RNDU"])].copy()
    for col in ("sp", "cty", "checklist_id"):
        d[col] = d[col].astype(str).astype("category")
    require(d.sp.nunique() == 82 and not d.isna().any().any(),
            "Unexpected filtered T3 dimensions or missing data")
    pub = pd.read_csv(T3/"Data_S3_results.tab", sep="\t").set_index("Band_code")
    require(pub.index.is_unique, "Duplicate Band_code in Data_S3_results.tab")
    county_info = pd.read_csv(T3/"Data_S1_counties.tab", sep="\t")
    species_info = pd.read_csv(T3/"Data_S2_species.tab", sep="\t")
    require(set(d.sp.unique()) == set(pub.index), "Species/posterior mismatch")
    require(len(set(pub.index) - set(species_info.band_code)) <= 1 and
            set(d.cty.unique()) <= set(county_info.eBird_county_code), "Unmapped T3 codes")
    masks, shifts, diagnostics = checklist_design(d)
    indices = d.groupby("sp", observed=True, sort=True).indices

    def fit(sp):
        return species_models(sp, d.iloc[indices[sp]], pub.loc[sp], masks)

    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        results = frame([row for rows in pool.map(fit, sorted(indices)) for row in rows])
    require(results.term.isin(TERMS).sum() == 82*5*3, "Incomplete T3 focal-interaction design")
    return results, t3_summary(results), shifts, diagnostics


def wdpa_metrics(g, global_cs):
    cs, other = g.num_obs_cs, g.num_obs_notcs
    positive_area = np.isfinite(g.gis_area) & g.gis_area.gt(0)
    density = cs[positive_area] / g.gis_area[positive_area]
    density_all = (cs+other)[positive_area] / g.gis_area[positive_area]
    result = dict(N=len(g), valid_area=int(positive_area.sum()), cs_records=cs.sum(),
                  noncs_records=other.sum(), global_cs_share=cs.sum()/global_cs,
                  cs_any=cs.gt(0).mean(), noncs_any=other.gt(0).mean(),
                  cs_only=((cs > 0) & (other == 0)).mean(),
                  neither=((cs == 0) & (other == 0)).mean(),
                  cs_ge10=cs.ge(10).mean(), cs_ge100=cs.ge(100).mean(),
                  cs_only_ge100=((cs >= 100) & (other == 0)).mean(),
                  cs_gt10_km2=density.gt(10).mean(), total_gt10_km2=density_all.gt(10).mean(),
                  cs_only_gt10_km2=(density.gt(10) & other[positive_area].eq(0)).mean(),
                  median_cs=cs.median(), median_cs_km2=density.median())
    for label, values in [("cs", cs), ("noncs", other)]:
        result.update({f"{label}_{k}": v for k, v in concentration(values).items()})
    return result


def lorenz_points(pid):
    fractions = np.arange(1, 21)/20
    out = pd.DataFrame(dict(axis="lorenz", pa_fraction=fractions))
    for source, col in [("cs", "num_obs_cs"), ("noncs", "num_obs_notcs")]:
        ordered = np.sort(pid[col].to_numpy(float))
        cumul = np.r_[0., ordered.cumsum()]
        out[source+"_cumulative_share"] = np.interp(
            fractions*len(pid), np.arange(len(cumul)), cumul/cumul[-1])
    return out


def taxa_breakdown(spp):
    source = pd.to_numeric(spp.cs, errors="raise")
    require(set(source.unique()) == {0, 1}, "Unrecognized CS indicator in spp.rds")
    d = pd.DataFrame(dict(source=source.astype(int), taxon=spp.taxonKey,
                          records=pd.to_numeric(spp["count"], errors="raise"),
                          tax=spp.tax.astype("string").fillna("Unclassified"),
                          red=spp.iucnRedListCategory.astype("string").fillna("Unknown")))
    require(d.records.ge(0).all(), "Missing or negative occurrence counts")
    d["broad_tax"] = d.tax.where(~spp.kingdom.eq("Plantae"), "Plants")
    d["threat"] = d.red.map({k: "Threatened" for k in ("CR", "EN", "VU")}).fillna(
        d.red.map({k: "NT/LC/DD/NE" for k in ("NT", "LC", "DD", "NE")})).fillna(d.red)
    rows = []
    for axis in ("tax", "broad_tax", "red", "threat"):
        for group, g in d.groupby(axis, sort=True):
            rec = dict(axis=axis, group=group, species_union=g.taxon.nunique(),
                       records_without_taxon_key=g.loc[g.taxon.isna(), "records"].sum())
            for value, label in [(1, "cs"), (0, "noncs")]:
                sub = g.loc[g.source == value]
                rec[label+"_species"] = sub.taxon.nunique()
                rec[label+"_records"] = sub.records.sum()
            total = rec["cs_records"] + rec["noncs_records"]
            rec["cs_record_fraction"] = rec["cs_records"]/total if total else np.nan
            rec["shared_species"] = rec["cs_species"]+rec["noncs_species"]-rec["species_union"]
            rows.append(rec)
    return frame(rows)


def study4():
    import pyreadr

    def rds(name):
        return pyreadr.read_r(str(T4/name))[None]

    pid = rds("pid.rds")
    require(len(pid) == 236845, "Unexpected PA universe")
    path = T4/"wdpa_without_geometry2.csv"
    with path.open(encoding="latin1") as f:
        sep = csv.Sniffer().sniff(f.readline(), delimiters=",;\t").delimiter
    area = pd.read_csv(path, sep=sep, encoding="latin1", usecols=["wdpa_pid", "gis_area"],
                       dtype={"wdpa_pid": "string"}, low_memory=False)
    for df in (area, pid):
        df["wdpa_pid"] = df.wdpa_pid.astype("string").str.strip().str.replace(
            r"^(\d+)\.0+$", r"\1", regex=True)
    area["gis_area"] = pd.to_numeric(area.gis_area, errors="coerce")
    area = area.drop_duplicates()
    require(not area.wdpa_pid.duplicated().any(), "Conflicting area entries for a WDPA PID")
    pid = pid.merge(area, on="wdpa_pid", how="left", validate="1:1")
    require(pid.gis_area.gt(0).any(), "WDPA area join produced no positive areas")
    for col in ("num_obs_cs", "num_obs_notcs"):
        pid[col] = pd.to_numeric(pid[col], errors="raise").fillna(0)
    pid["flagship"] = np.where(pid.desig_eng.astype("string").str.contains(
        r"National Park|World Heritage", case=False, na=False), "National Park / World Heritage", "Other")
    total = pid.num_obs_cs.sum()
    records = [dict(axis="global", group="Global", **wdpa_metrics(pid, total))]
    for col in ("continent", "iucn_cat", "GOV_TYPE", "flagship"):
        labels = pid[col].astype("string").fillna("Unknown")
        for group, sub in pid.groupby(labels, sort=True):
            records.append(dict(axis=col, group=group, **wdpa_metrics(sub, total)))
    spp = rds("spp.rds")
    require(len(spp) == 949478, "Unexpected species-by-source universe")
    breakdown = pd.concat([lorenz_points(pid), taxa_breakdown(spp)], ignore_index=True)
    return frame(records), breakdown, dict(pa_rows=len(pid), species_source_rows=len(spp),
                                           species_keys=spp.taxonKey.nunique())


def scorecard(t1, t2, t3, t4, t1diag, t2diag, t3diag):
    """Operational design rules fixed before fitting; outcomes only populate endpoint columns.

    G1: measured checklist effort components in original estimator. G2: exposure/
    spatial ascertainment (study-specific proxy). G3: adequate observation density.
    These are operational cutoffs for this stress test, not validated universal limits.
    """
    rows = []

    def row(study, g1, g2, g3, endpoint, before, after, **details):
        record = dict(study=study, empirical_endpoint=endpoint, reference=before,
                      comparison=after, difference=after-before, **details)
        for i, (name, val, threshold, direction) in enumerate((g1, g2, g3), 1):
            require(np.isfinite(val), f"Missing gate input for {study}: {name}")
            record.update({f"gate{i}_measure": name, f"gate{i}_value": val,
                           f"gate{i}_rule": f"{direction} {threshold}",
                           f"gate{i}_pass": bool(val >= threshold if direction == ">=" else val <= threshold)})
        rows.append(record)

    b = t1.loc[t1.analysis.eq("main") & t1.outcome.eq("ShannonBD")].set_index("specification")
    row("T1", ("separate effort components used", 0, 1, ">="),
        ("zero-imputed exposure fraction", t1diag["imputed"], .10, "<="),
        ("fraction with at most three observers", t1diag["sparse"], .40, "<="),
        "PI coefficient on ShannonBD: Duration to separate effort",
        b.at["Baseline", "beta"], b.at["Effort-Adjusted", "beta"],
        reference_p=b.at["Baseline", "p"], comparison_p=b.at["Effort-Adjusted", "p"])
    b = t2.loc[t2.outcome.eq("All")].set_index("specification")
    row("T2", ("checklist effort used", 0, 1, ">="),
        ("absolute log D:A median effort-density ratio", abs(np.log(t2diag["effort_ratio_D_A"])),
         np.log(1.25), "<="), ("fraction eligible at k=100", t2diag["eligible100"], .80, ">="),
        "D vs A fitted percent contrast: raw species density to rare100",
        b.at["spp_density", "pct_D_vs_A_original_scale"], b.at["rare100", "pct_D_vs_A_original_scale"],
        reference_p=b.at["spp_density", "p_D"], comparison_p=b.at["rare100", "p_D"])
    summary = t3.loc[t3.subset == "published_significant"].set_index("model")
    for label, design, comparison in [("T3", 0, 1), ("T3-M2", 2, 2),
                                      ("T3-M3", 3, 3), ("T3-M4", 4, 4)]:
        m = t3diag[MODELS[design]]
        b = summary.loc[MODELS[comparison]]
        row(label, ("fraction with both effort measures used",
                    m["effort_complete"]*m["effort_used"], 1, ">="),
            ("maximum absolute pre/post SMD: land, air, road", m["max_spatial_smd"], .10, "<="),
            ("median checklists per county-period", m["median_per_period"], 100, ">="),
            "published nonzero intervals retaining sign and p<.05: M0 to "+MODELS[comparison],
            summary.at[MODELS[0], "same_sign_significant_fraction"], b.same_sign_significant_fraction,
            comparison_survived=b.same_sign_significant, denominator=b.planned, estimated=b.estimated)
    b = t4.loc[t4.axis.eq("global")].iloc[0]
    row("T4", ("checklist effort used", 0, 1, ">="),
        ("fraction of CS records in top 5% of PAs", b.cs_top05, .50, "<="),
        ("valid-area fraction exceeding 10 CS records/km2", b.cs_gt10_km2, .50, ">="),
        "CS-only PA fraction at >=1 versus >=100 CS records", b.cs_only, b.cs_only_ge100)
    return frame(rows)


FILES = ("table1a_t1_zhang2026_effort_and_iv", "table1b_t1_zhang2026_safe_operating_space",
         "table2a_t2_estien2024_redlining_decomposition", "table2b_t2_estien2024_clade_and_city_audit",
         "table2c_t2_grade_medians", "table3a_t3_schrimpf2021_all82_species_nb2",
         "table3b_t3_schrimpf2021_ablation_summary", "table3c_t3_checklist_shifts",
         "table4a_t4_mandeville2023_wdpa_concentration", "table4b_t4_mandeville2023_lorenz_and_taxa",
         "table5_unified_3gate_diagnostic_scorecard")


def records(df):
    return df.to_dict("records")


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    os.environ.update(GDAL_PAM_ENABLED="NO", PROJ_NETWORK="OFF")
    from threadpoolctl import threadpool_limits
    import pyarrow
    import pyreadr
    import statsmodels

    started = perf_counter()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        print("T1: county-month fixed effects and province holdouts", flush=True)
        a1, b1, d1 = study1()
        print("T2: polygon assemblages and grade contrasts", flush=True)
        a2, b2, c2, d2 = study2()
        print("T3: 82 species, five NB2 fits each", flush=True)
        a3, b3, c3, d3 = study3()
        print("T4: protected areas and species-by-source counts", flush=True)
        a4, b4, d4 = study4()
    card = scorecard(a1, a2, b3, a4, d1, d2, d3)
    checks = b3.loc[b3.model.eq(MODELS[0]) & b3.subset.eq("all")].iloc[0]
    complete = a3.status.eq("ok").all()
    agree = bool(checks.r_gt_090 and (checks[["r_land", "r_road", "r_air"]] > .90).all())
    term_checks = []
    for term, g in a3.loc[a3.model.eq(MODELS[0])].groupby("term", sort=True):
        pairs = g[["beta", "published"]].dropna()
        r = pairs.beta.corr(pairs.published)
        term_checks.append(dict(term=term, species=len(pairs), r=r, r_gt_090=len(pairs)==82 and r>.90))
    tables = (a1, b1, a2, b2, c2, a3, b3, c3, a4, b4, card)
    methods = dict(
        T1="County and year-month FE. Separate effort is log1p(BT), log1p(BN). "
           "County-cluster CR1 and t(G-1). IV keeps singletons. LOPO fits ridge(alpha=10) "
           "without county FE, estimates cutoffs and scales on training provinces, and "
           "bootstraps paired province RMSE gains 10,000 times.",
        T2="Grade A reference, city intercepts, HC3 normal inference. Raw observation counts "
           "include unnamed records. Rarefaction uses named records, 100 draws without replacement. "
           "Native richness is standardized within the native pool. Native share uses common "
           "all-species draws or a common coverage sample size. C80 uses interpolation only. "
           "Habitat controls and log outcomes use eligible complete cases. Log1p percent "
           "contrasts apply to one plus density; original-scale contrasts are also reported.",
        T3="Fixed-alpha log-link NB2, unpenalized county FE, observed-information county CR1, "
           "two-sided t(G-1). Published medians are from a Bayesian random-intercept model. "
           "Sparse and shift masks are drawn once per checklist across species. "
           "Published significance means the archived interval excludes zero. Empirical "
           "retention requires matching its sign and p<0.05; failed fits remain in denominators.",
        T4="All PAs enter coverage and concentration. Positive finite gis_area is required "
           "for density metrics. Lorenz curves rank each source separately and interpolate "
           "at exact 5-percent increments, with implicit origin (0,0). Taxon counts use "
           "distinct taxonKey within each source and stratum.",
        scorecard="Gate 1 is original internal effort use, Gate 2 is ascertainment or spatial "
                  "balance, Gate 3 is sampling support. Study-specific cutoffs are operational "
                  "choices and all indicators precede regression. Endpoint columns use fitted "
                  "contrasts or observed threshold sensitivities.")
    summary = dict(seed=SEED, packages=dict(numpy=np.__version__, pandas=pd.__version__,
                   statsmodels=statsmodels.__version__, pyarrow=pyarrow.__version__,
                   pyreadr=pyreadr.__version__), methods=methods, table_rows=dict(zip(FILES, map(len, tables))),
                   T1=dict(**d1, models=records(a1), safe_operating_space=records(
                       b1.loc[b1.analysis.ne("LOPO_fold")])),
                   T2=dict(**d2, models=records(a2), clades_and_cities=records(b2), medians=records(c2)),
                   T3=dict(all_fits_estimable=complete, m0_pooled_and_each_r_gt_090=agree,
                           m0_correlations_by_coefficient=term_checks, checklist_design=d3,
                           comparisons=records(b3), shifts=records(c3),
                           failed_fits=records(a3.loc[a3.status.ne("ok"), ["sp","model","status"]]
                                               .drop_duplicates())),
                   T4=dict(**d4, concentration=records(a4), lorenz_and_taxa=records(b4)),
                   scorecard=records(card))
    with TemporaryDirectory(prefix=".stage-", dir=OUT) as temp:
        stage = Path(temp)
        for name, df in zip(FILES, tables):
            df.to_csv(stage/(name+".csv"), index=False, encoding="utf-8-sig", lineterminator="\n")
        (stage/"summary_key_metrics.json").write_text(
            json.dumps(json_value(summary), ensure_ascii=False, indent=2, allow_nan=False)+"\n",
            encoding="utf-8")
        for path in sorted(stage.iterdir()):
            path.replace(OUT/path.name)
    print(f"Saved {len(tables)} tables and summary in {perf_counter()-started:.1f}s to {OUT}")
    print(f"M0 versus published medians: pooled r={checks.r_published:.4f}, "
          f"land={checks.r_land:.4f}, road={checks.r_road:.4f}, air={checks.r_air:.4f}")
    if not complete or not agree:
        raise SystemExit("T3 verification did not pass. See T3 in summary_key_metrics.json.")


if __name__ == "__main__":
    main()
