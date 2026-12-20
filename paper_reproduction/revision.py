"""Analyses added in response to the mentor's review (December 2026).

1. Urban/rural adjustment. The paper's negative-binomial model (store count
   within 5 km on percent Black, poverty, income) is re-fitted with log population
   density, and then with log density plus county fixed effects. The same three
   specifications are fitted for log nearest-store distance (OLS), all with
   county-clustered standard errors. Residual Moran's I shows how much spatial
   dependence each model leaves.

2. Percent-Black quartiles within population-density quartiles, to see whether
   the statewide racial gradient survives inside density strata.

3. A null benchmark for Moran's I. Neighbouring tracts share their nearest store,
   so distance-based access measures are autocorrelated even when stores are
   placed at random. The 183 in-state stores are re-placed at random (a) uniformly
   over the state and (b) in proportion to tract population, the out-of-state
   stores are kept, and Moran's I and the share of tracts with no store within
   5 km are recomputed for each draw.

4. Stores per population (the Aim 3 specification). Stores strictly inside each
   tract are counted and modelled with log tract population as an offset, so the
   ratios are rate ratios for stores per resident.

5. Field verification. The seven sentinel products of the Dangerous Beauty
   project were bought on one receipt at Beauty World, 1418 Avondale Drive,
   Durham (2026-08-04). That store is located in the OpenStreetMap extract by its
   address, and its tract and the tracts for which it is the nearest store are
   reported.

Nothing here draws figures or writes files.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from esda.moran import Moran
from libpysal.weights import Queen
from shapely import contains_xy
from sklearn.neighbors import BallTree

PROJECTED_CRS = 32119  # NAD83 / North Carolina (m)
COVARS = "pct_black + poverty_rate + inc10k"
SPECS = {
    "base": COVARS,
    "density": COVARS + " + log_density",
    "density_county_fe": COVARS + " + log_density + C(COUNTYFP)",
}
TERMS = ["pct_black", "poverty_rate", "inc10k", "log_density"]


def model_frame(tracts):
    m = tracts.dropna(subset=["store_count_5km", "pct_black", "poverty_rate",
                              "median_income", "total_pop"]).copy().reset_index(drop=True)
    m["inc10k"] = m["median_income"] / 10000.0
    m["density"] = m["total_pop"] / (pd.to_numeric(m["ALAND"], errors="coerce") / 1e6)
    m["log_density"] = np.log(m["density"])
    m["log_nearest_km"] = np.log(m["nearest_store_km"])
    return m


def _terms(fit, cl, per10=False):
    out = {}
    for t in TERMS:
        if t not in fit.params:
            continue
        lo, hi = cl.conf_int().loc[t]
        out[t] = {"coef": float(fit.params[t]), "p_model": float(fit.pvalues[t]),
                  "p_county_clustered": float(cl.pvalues[t]),
                  "ratio": float(np.exp(fit.params[t])),
                  "ratio_lo_clustered": float(np.exp(lo)), "ratio_hi_clustered": float(np.exp(hi))}
        if t == "pct_black":
            out[t]["ratio_per_10pp"] = float(np.exp(10 * fit.params[t]))
    return out


def adjusted_models(tracts, permutations, seed):
    m = model_frame(tracts)
    groups = pd.factorize(m["COUNTYFP"])[0]
    w = Queen.from_dataframe(gpd.GeoDataFrame(m, geometry="geometry"), use_index=False)
    w.transform = "r"
    count, dist = {}, {}
    for name, rhs in SPECS.items():
        f = "store_count_5km ~ " + rhs
        fit = smf.glm(f, data=m, family=sm.families.NegativeBinomial()).fit()
        cl = smf.glm(f, data=m, family=sm.families.NegativeBinomial()).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
        np.random.seed(seed)
        rm = Moran(fit.resid_pearson.values, w, permutations=permutations)
        count[name] = {"n": int(fit.nobs), "aic": float(fit.aic), "terms": _terms(fit, cl),
                       "residual_moran_I": float(rm.I), "residual_moran_p": float(rm.p_sim)}
        if name == "density":
            nb2 = smf.negativebinomial(f, data=m).fit(disp=0, maxiter=300)
            count[name]["estimated_alpha"] = {
                "alpha": float(nb2.params["alpha"]),
                "terms": {t: {"irr": float(np.exp(nb2.params[t])), "p": float(nb2.pvalues[t])}
                          for t in TERMS}}
        g = "log_nearest_km ~ " + rhs
        o = smf.ols(g, data=m).fit()
        ocl = smf.ols(g, data=m).fit(cov_type="cluster", cov_kwds={"groups": groups})
        dist[name] = {"n": int(o.nobs), "terms": _terms(o, ocl)}
        # percent change in nearest distance per 10 points of percent Black
        dist[name]["pct_change_per_10pp_black"] = float(100 * (np.exp(10 * o.params["pct_black"]) - 1))
    rho = float(m["pct_black"].corr(m["log_density"], method="spearman"))
    return {"store_count_nb": count, "log_nearest_km_ols": dist,
            "spearman_pct_black_vs_log_density": rho}


def race_within_density(tracts):
    m = model_frame(tracts)
    m["density_q"] = pd.qcut(m["density"].rank(method="first"), 4,
                             labels=["D1 lowest", "D2", "D3", "D4 highest"])
    m["black_q"] = pd.qcut(m["pct_black"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    rows = []
    for (dq, bq), sub in m.groupby(["density_q", "black_q"], observed=True):
        rows.append({"density_quartile": str(dq), "black_quartile": str(bq), "tracts": int(len(sub)),
                     "median_nearest_km": round(float(sub["nearest_store_km"].median()), 1),
                     "pct_no_store_5km": round(float(100 * (sub["store_count_5km"] == 0).mean()), 1)})
    med_density = {str(k): round(float(v), 0) for k, v in
                   m.groupby("black_q", observed=True)["density"].median().items()}
    return rows, med_density


def moran_null(tracts, stores, strict, draws=200, seed=42):
    tp = tracts.to_crs(PROJECTED_CRS)
    w = Queen.from_dataframe(tracts, use_index=False)
    w.transform = "r"
    cen = tp.geometry.centroid
    C = np.c_[cen.x, cen.y]
    sp = stores.to_crs(PROJECTED_CRS).geometry
    inside = stores.index.isin(strict.index)
    S_out = np.c_[sp[~inside].x, sp[~inside].y]
    n_in = int(inside.sum())
    outline = tp.geometry.union_all()
    xmin, ymin, xmax, ymax = outline.bounds
    geoms = tp.geometry.values
    pw = (tracts["total_pop"] / tracts["total_pop"].sum()).values
    rng = np.random.default_rng(seed)

    def metrics(S):
        bt = BallTree(S)
        d = bt.query(C, k=1)[0][:, 0] / 1000
        c = bt.query_radius(C, r=5000, count_only=True)
        return d, c

    def I(x):
        return float(Moran(x, w, permutations=0).I)

    def uniform(k):
        got = []
        while sum(len(g) for g in got) < k:
            x, y = rng.uniform(xmin, xmax, 4 * k), rng.uniform(ymin, ymax, 4 * k)
            keep = contains_xy(outline, x, y)
            got.append(np.c_[x[keep], y[keep]])
        return np.vstack(got)[:k]

    def pop_weighted(k):
        idx = rng.choice(len(tp), size=k, p=pw)
        xy = gpd.GeoSeries(geoms[idx], crs=PROJECTED_CRS).sample_points(1, rng=rng).get_coordinates()
        return xy[["x", "y"]].values

    d_obs, c_obs = metrics(np.c_[sp.x, sp.y])
    obs = {"I_distance": I(d_obs), "I_count": I(c_obs), "pct_no_store_5km": float(100 * (c_obs == 0).mean())}
    rec = {"uniform": [], "population_weighted": []}
    for _ in range(draws):
        for name, fn in (("uniform", uniform), ("population_weighted", pop_weighted)):
            d, c = metrics(np.vstack([fn(n_in), S_out]))
            rec[name].append((I(d), I(c), float(100 * (c == 0).mean())))
    out = {"draws": draws, "seed": seed, "stores_randomised": n_in,
           "observed_recomputed": obs, "null": {}}
    for name, v in rec.items():
        a = pd.DataFrame(v, columns=["I_distance", "I_count", "pct_no_store_5km"])
        out["null"][name] = {
            col: {"mean": float(a[col].mean()), "lo95": float(a[col].quantile(0.025)),
                  "hi95": float(a[col].quantile(0.975)),
                  "share_ge_observed": float((a[col] >= obs[col]).mean())}
            for col in a.columns}
    return out


def stores_in_tract(tracts, strict):
    sj = gpd.sjoin(strict.to_crs(4326), tracts.to_crs(4326)[["GEOID", "geometry"]],
                   how="inner", predicate="within")
    return tracts["GEOID"].map(sj.groupby("GEOID").size()).fillna(0).astype(int)


def per_capita_models(tracts, strict):
    t = tracts.copy()
    t["stores_in_tract"] = stores_in_tract(t, strict)
    m = model_frame(t)
    m["log_pop"] = np.log(m["total_pop"])
    groups = pd.factorize(m["COUNTYFP"])[0]
    out = {"n": int(len(m)), "stores_matched": int(m["stores_in_tract"].sum()),
           "tracts_with_store": int((m["stores_in_tract"] > 0).sum()),
           "stores_per_10k_residents": float(1e4 * m["stores_in_tract"].sum() / m["total_pop"].sum()),
           "models": {}}
    for name, rhs in SPECS.items():
        f = "stores_in_tract ~ " + rhs
        fit = smf.glm(f, data=m, family=sm.families.NegativeBinomial(), offset=m["log_pop"]).fit()
        cl = smf.glm(f, data=m, family=sm.families.NegativeBinomial(), offset=m["log_pop"]).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
        out["models"][name] = {"terms": _terms(fit, cl)}
    nb2 = smf.negativebinomial("stores_in_tract ~ " + SPECS["density"], data=m,
                               offset=m["log_pop"]).fit(disp=0, maxiter=300)
    out["density_estimated_alpha"] = {"alpha": float(nb2.params["alpha"]),
                                      "irr_pct_black": float(np.exp(nb2.params["pct_black"])),
                                      "p_pct_black": float(nb2.pvalues["pct_black"])}
    return out


VERIFIED_STORE = {"name": "Beauty World", "address": "1418 Avondale Drive", "city": "Durham",
                  "receipt": "47517", "purchase_date": "2026-08-04", "sentinel_products": 7}


def verified_store(tracts, stores):
    hit = stores[(stores["name"] == VERIFIED_STORE["name"]) &
                 (stores["address"].fillna("").str.strip() == VERIFIED_STORE["address"])]
    if len(hit) != 1:
        return {"found": False, "matches": int(len(hit))}
    tp = tracts.to_crs(PROJECTED_CRS)
    cen = tp.geometry.centroid
    sp = stores.to_crs(PROJECTED_CRS).geometry
    nearest = BallTree(np.c_[sp.x, sp.y]).query(np.c_[cen.x, cen.y], k=1)[1][:, 0]
    pos = stores.index.get_loc(hit.index[0])
    served = tracts[nearest == pos]
    home = gpd.sjoin(hit.to_crs(4326), tracts.to_crs(4326)[["GEOID", "pct_black", "geometry"]],
                     how="left", predicate="within").iloc[0]
    return {"found": True, **VERIFIED_STORE, "store_id": int(hit.iloc[0]["store_id"]),
            "tract_geoid": str(home["GEOID"]), "tract_pct_black": float(home["pct_black"]),
            "nearest_store_for_tracts": int(len(served)),
            "nearest_store_for_population": int(served["total_pop"].sum()),
            "nearest_store_for_counties": sorted(served["COUNTYFP"].unique().tolist())}


def svi_models(tracts, strict, svi_csv):
    """CDC/ATSDR SVI 2022 (tract, 2020 geography). RPL_THEMES is the overall
    percentile rank (0 to 1; -999 = missing). Ratios are per 10 percentile points.
    Both outcomes (stores within 5 km; stores inside the tract per resident) and
    all three specifications, with county-clustered intervals."""
    svi = pd.read_csv(svi_csv, dtype={"FIPS": str}, encoding="utf-8-sig")
    svi["FIPS"] = svi["FIPS"].str.zfill(11)
    keep = ["FIPS", "RPL_THEMES", "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4"]
    svi = svi[keep].replace(-999, np.nan)
    t = tracts.copy()
    t["stores_in_tract"] = stores_in_tract(t, strict)
    t = t.merge(svi, left_on="GEOID", right_on="FIPS", how="left")
    m = model_frame(t).dropna(subset=["RPL_THEMES"]).reset_index(drop=True)
    m["svi10"] = 10 * m["RPL_THEMES"]
    m["log_pop"] = np.log(m["total_pop"])
    groups = pd.factorize(m["COUNTYFP"])[0]
    specs = {"base": "svi10", "density": "svi10 + log_density",
             "density_county_fe": "svi10 + log_density + C(COUNTYFP)"}
    out = {"n": int(len(m)), "tracts_unmatched": int(model_frame(t)["RPL_THEMES"].isna().sum()),
           "spearman_svi_vs_log_density": float(m["svi10"].corr(m["log_density"], method="spearman")),
           "spearman_svi_vs_pct_black": float(m["svi10"].corr(m["pct_black"], method="spearman")),
           "count_5km": {}, "per_resident": {}}
    for name, rhs in specs.items():
        for key, f, off in (("count_5km", "store_count_5km ~ " + rhs, None),
                            ("per_resident", "stores_in_tract ~ " + rhs, m["log_pop"])):
            fam = sm.families.NegativeBinomial()
            fit = smf.glm(f, data=m, family=fam, offset=off).fit()
            cl = smf.glm(f, data=m, family=fam, offset=off).fit(cov_type="cluster", cov_kwds={"groups": groups})
            lo, hi = cl.conf_int().loc["svi10"]
            out[key][name] = {"ratio": float(np.exp(fit.params["svi10"])), "lo": float(np.exp(lo)),
                              "hi": float(np.exp(hi)), "p_clustered": float(cl.pvalues["svi10"])}
    q = pd.qcut(m["RPL_THEMES"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    out["quartiles"] = [{"svi_quartile": str(k), "tracts": int(len(g)),
                         "median_nearest_km": round(float(g["nearest_store_km"].median()), 1),
                         "pct_no_store_5km": round(float(100 * (g["store_count_5km"] == 0).mean()), 1),
                         "median_density": round(float(g["density"].median()), 0)}
                        for k, g in m.groupby(q, observed=True)]
    return out


def compute_revision(tracts, stores, strict, permutations=999, seed=42, null_draws=200, svi_csv=None,
                     classification_csv=None):
    within, med_density = race_within_density(tracts)
    return {
        "adjusted_models": adjusted_models(tracts, permutations, seed),
        "race_within_density": within,
        "median_density_by_black_quartile": med_density,
        "moran_null": moran_null(tracts, stores, strict, draws=null_draws, seed=seed),
        "per_capita_models": per_capita_models(tracts, strict),
        "verified_store": verified_store(tracts, stores),
        "svi": svi_models(tracts, strict, svi_csv) if svi_csv else None,
        "store_type": store_type_models(tracts, stores, strict, classification_csv, svi_csv) if classification_csv else None,
    }


# ---------------------------------------------------------------------------
# 6. Store type. Hair adhesives are sold mainly by independent beauty-supply
#    stores; the extract also holds national beauty chains and cosmetics or
#    fragrance stores that do not sell them. In-state stores carry a class
#    confirmed by the author (data/reference/store_classification_nc.csv).
#    Out-of-state stores, used only so border tracts can reach their nearest
#    store, are classed by the same name rules, unreviewed.

NOT_ADHESIVE = ["bath & body", "bath and body", "sephora", "lush", "merle norman", "perfum", "fragrance",
                "aveda", "body shop", "mac cosmetics", "origins", "l'occitane", "avon", "gnc", "buff city",
                "bareminerals", "bluemercury", "super clips", "permanent cosmetics", "skincare",
                "cosmetics company", "quill", "ultatan", "natural cosmetics"]
CHAIN = ["ulta beauty", "sally", "cosmoprof"]
ADHESIVE = ["beauty supply", "beauty world", "wig", "beauty giant", "beauty outlet", "hair", "beauty box",
            "beauty supplies", "k discount"]


def name_class(name):
    l = (name or "").lower()
    if any(k in l for k in NOT_ADHESIVE):
        return "not adhesive retail"
    if any(k in l for k in CHAIN):
        return "national chain"
    if any(k in l for k in ADHESIVE):
        return "hair-adhesive retail"
    return "not adhesive retail"


def classify_stores(stores, strict, classification_csv):
    conf = pd.read_csv(classification_csv)
    conf_map = dict(zip(conf["store_id"], conf["confirmed_class"]))
    cls = stores["name"].map(name_class)
    inside = stores.index.isin(strict.index)
    cls[inside] = stores.loc[inside, "store_id"].map(conf_map)
    if cls[inside].isna().any():
        raise ValueError("in-state store missing from the classification file")
    return cls


def svi_robustness(ms, svi_csv):
    """Adhesive retail only, stores per resident. (a) Each SVI theme on its own,
    so the result is not carried by the minority-status theme alone; (b) SVI and
    percent Black together; (c) residual Moran's I; (d) leave-one-county-out."""
    th = pd.read_csv(svi_csv, dtype={"FIPS": str}, encoding="utf-8-sig")
    th["FIPS"] = th["FIPS"].str.zfill(11)
    th = th[["FIPS", "RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4"]].replace(-999, np.nan)
    m = ms.drop(columns=[c for c in th.columns if c in ms.columns and c != "FIPS"]).merge(th, on="FIPS", how="left")
    m = m.reset_index(drop=True)
    groups = pd.factorize(m["COUNTYFP"])[0]
    fam = sm.families.NegativeBinomial()

    def rr(f, var, scale=1):
        cl = smf.glm(f, data=m, family=fam, offset=m["log_pop"]).fit(cov_type="cluster", cov_kwds={"groups": groups})
        lo, hi = cl.conf_int().loc[var]
        return {"ratio": float(np.exp(scale * cl.params[var])), "lo": float(np.exp(scale * lo)),
                "hi": float(np.exp(scale * hi)), "p_clustered": float(cl.pvalues[var])}
    out = {"themes": {}}
    for k in ("RPL_THEME1", "RPL_THEME2", "RPL_THEME3", "RPL_THEME4"):
        m["x"] = 10 * m[k]
        out["themes"][k] = {"density": rr("stores_in_tract ~ x + log_density", "x"),
                            "density_county_fe": rr("stores_in_tract ~ x + log_density + C(COUNTYFP)", "x")}
    out["joint"] = {"svi10": rr("stores_in_tract ~ svi10 + pct_black + log_density", "svi10"),
                    "pct_black_per_10pp": rr("stores_in_tract ~ svi10 + pct_black + log_density", "pct_black", 10)}
    w = Queen.from_dataframe(gpd.GeoDataFrame(m, geometry="geometry"), use_index=False)
    w.transform = "r"
    g = smf.glm("stores_in_tract ~ svi10 + log_density", data=m, family=fam, offset=m["log_pop"]).fit()
    np.random.seed(42)
    mo = Moran(g.resid_pearson.values, w, permutations=999)
    out["residual_moran_I"], out["residual_moran_p"] = float(mo.I), float(mo.p_sim)
    loco = []
    for cty in sorted(m["COUNTYFP"].unique()):
        mm = m[m["COUNTYFP"] != cty]
        gg = smf.glm("stores_in_tract ~ svi10 + log_density", data=mm, family=fam,
                     offset=np.log(mm["total_pop"])).fit()
        loco.append(float(np.exp(gg.params["svi10"])))
    out["leave_one_county_out"] = {"min": min(loco), "max": max(loco)}
    return out


def store_type_models(tracts, stores, strict, classification_csv, svi_csv=None):
    cls = classify_stores(stores, strict, classification_csv)
    subsets = {"adhesive": cls == "hair-adhesive retail",
               "adhesive_plus_chains": cls.isin(["hair-adhesive retail", "national chain"])}
    tp = tracts.to_crs(PROJECTED_CRS)
    cen = tp.geometry.centroid
    XY = np.c_[cen.x, cen.y]
    sp = stores.to_crs(PROJECTED_CRS).geometry
    inside = stores.index.isin(strict.index)
    svi = None
    if svi_csv:
        svi = pd.read_csv(svi_csv, dtype={"FIPS": str}, encoding="utf-8-sig")[["FIPS", "RPL_THEMES"]]
        svi["FIPS"] = svi["FIPS"].str.zfill(11)
        svi = svi.replace(-999, np.nan)
    out = {"counts_in_state": {k: int(v) for k, v in cls[inside].value_counts().items()},
           "median_tract_pct_black_by_class": {}}
    home = gpd.sjoin(strict.to_crs(4326), tracts.to_crs(4326)[["pct_black", "geometry"]],
                     how="left", predicate="within")
    for k, v in home.groupby(cls[inside].reindex(home.index))["pct_black"].median().items():
        out["median_tract_pct_black_by_class"][k] = float(v)
    for sub, mask in subsets.items():
        S = np.c_[sp[mask].x, sp[mask].y]
        bt = BallTree(S)
        t = tracts.copy()
        t["nearest_store_km"] = bt.query(XY, k=1)[0][:, 0] / 1000
        t["store_count_5km"] = bt.query_radius(XY, r=5000, count_only=True)
        t["stores_in_tract"] = stores_in_tract(t, strict[mask[inside]])
        if svi is not None:
            t = t.merge(svi, left_on="GEOID", right_on="FIPS", how="left")
        m = model_frame(t)
        m["log_pop"] = np.log(m["total_pop"])
        groups = pd.factorize(m["COUNTYFP"])[0]
        res = {"stores_in_state": int(mask[inside].sum()), "n": int(len(m)),
               "pct_no_store_5km": float(100 * (m["store_count_5km"] == 0).mean()),
               "median_nearest_km": float(m["nearest_store_km"].median())}
        q = pd.qcut(m["pct_black"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
        res["quartiles"] = [{"quartile": str(k), "median_nearest_km": round(float(g["nearest_store_km"].median()), 1),
                             "pct_no_store_5km": round(float(100 * (g["store_count_5km"] == 0).mean()), 1)}
                            for k, g in m.groupby(q, observed=True)]
        res["models"] = {}
        for name, rhs in SPECS.items():
            r = {}
            for key, f, fam, off in (
                    ("count_5km", "store_count_5km ~ " + rhs, sm.families.NegativeBinomial(), None),
                    ("per_resident", "stores_in_tract ~ " + rhs, sm.families.NegativeBinomial(), m["log_pop"])):
                fit = smf.glm(f, data=m, family=fam, offset=off).fit()
                cl = smf.glm(f, data=m, family=fam, offset=off).fit(cov_type="cluster", cov_kwds={"groups": groups})
                r[key] = _terms(fit, cl)["pct_black"]
            o = smf.ols("np.log(nearest_store_km) ~ " + rhs, data=m).fit(
                cov_type="cluster", cov_kwds={"groups": groups})
            lo, hi = o.conf_int().loc["pct_black"]
            r["log_distance_pct_per_10pp"] = {
                "est": float(100 * (np.exp(10 * o.params["pct_black"]) - 1)),
                "lo": float(100 * (np.exp(10 * lo) - 1)), "hi": float(100 * (np.exp(10 * hi) - 1)),
                "p_county_clustered": float(o.pvalues["pct_black"])}
            res["models"][name] = r
        if svi is not None:
            ms = m.dropna(subset=["RPL_THEMES"]).copy()
            ms["svi10"] = 10 * ms["RPL_THEMES"]
            g2 = pd.factorize(ms["COUNTYFP"])[0]
            res["svi"] = {}
            for name, rhs in {"base": "svi10", "density": "svi10 + log_density",
                              "density_county_fe": "svi10 + log_density + C(COUNTYFP)"}.items():
                r = {}
                for key, f, off in (("count_5km", "store_count_5km ~ " + rhs, None),
                                    ("per_resident", "stores_in_tract ~ " + rhs, ms["log_pop"])):
                    cl = smf.glm(f, data=ms, family=sm.families.NegativeBinomial(), offset=off).fit(
                        cov_type="cluster", cov_kwds={"groups": g2})
                    lo, hi = cl.conf_int().loc["svi10"]
                    r[key] = {"ratio": float(np.exp(cl.params["svi10"])), "lo": float(np.exp(lo)),
                              "hi": float(np.exp(hi)), "p_clustered": float(cl.pvalues["svi10"])}
                res["svi"][name] = r
            if sub == "adhesive":
                res["svi_robustness"] = svi_robustness(ms, svi_csv)
        out[sub] = res
    return out
