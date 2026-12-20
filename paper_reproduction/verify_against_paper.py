#!/usr/bin/env python3
"""Check that the numbers printed in the manuscript match the computed results.

    python reproduce.py
    python verify_against_paper.py            # exit code 0 = everything matches

Each check below pairs a value typed from the manuscript (the `paper` column)
with the value `reproduce.py` computed (the `computed` column), and also confirms
that the manuscript text really contains that number as written. A final group of
checks confirms that Tables 1 and 2 in the .tex are identical to the rows the code
generates, that the manuscript contains no en or em dashes, and that no drafting
markers such as CONFIRM are left in it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TEX = HERE.parent / "manuscript" / "fletcher_mulrooney_2026.tex"

rows = []   # (ok, where, paper, computed)


def squash(text):
    return re.sub(r"\s+", " ", text)


def strip_comments(tex):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.split("\n"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=HERE / "results" / "results.json")
    ap.add_argument("--tex", type=Path, default=DEFAULT_TEX)
    args = ap.parse_args(argv)
    if not args.results.exists():
        sys.exit("results/results.json not found. Run `python reproduce.py` first.")
    R = json.loads(args.results.read_text())
    raw_tex = args.tex.read_text(encoding="utf-8")
    tex = squash(strip_comments(raw_tex))

    def check(where, paper, computed, nd=None, tex_strings=(), op="eq"):
        got = round(computed, nd) if nd is not None and computed is not None else computed
        ok = (got == paper) if op == "eq" else (got < paper)
        missing = [t for t in tex_strings if squash(t) not in tex]
        if missing:
            ok = False
            where += f"  [text missing: {missing}]"
        rows.append((ok, where, paper if op == "eq" else f"< {paper}", got))

    st, mo, sp = R["statewide"], R["moran"], R["spearman"]
    nb, de = R["negative_binomial"], R["density_quartiles"]
    metro = {m["metro"]: m for m in R["metros"]}

    # ---- statewide counts (Abstract, Methods 2.1, Results 3.1, Limitations)
    check("tracts analysed", 2649, st["tracts"], tex_strings=["2{,}649"])
    check("tracts in file", 2672, st["tracts_in_file"], tex_strings=["2{,}672"])
    check("zero-population tracts excluded", 23, st["zero_population_tracts_excluded"], tex_strings=["23 zero-population"])
    check("population, millions", 10.5, st["population"] / 1e6, 1, ["10.5~million"])
    check("stores in extract", 349, st["stores_in_extract"], tex_strings=["349"])
    check("stores inside the state", 183, st["stores_inside_state"], tex_strings=["183 inside the state"])
    check("stores mapped in Fig. 1 (state + 8 km)", 188, st["stores_mapped_within_8km_of_state"], tex_strings=["188 extracted stores"])
    check("stores more than 8 km outside", 161, st["stores_outside_state"], tex_strings=["161 of its 349"])
    check("...of which inside NC bounding box", 156, st["stores_outside_but_inside_state_bbox"], tex_strings=["156 of those"])
    check("% tracts with no store within 5 km", 67.5, st["pct_no_store_5km"], 1, ["67.5"])
    check("median nearest store, km", 9.3, st["nearest_km_median"], 1, ["9.3~km"])
    check("IQR lower, km", 3.9, st["nearest_km_q1"], 1, ["3.9 to 20.4"])
    check("IQR upper, km", 20.4, st["nearest_km_q3"], 1)
    check("median tract percent Black", 14.7, st["median_pct_black"], 1, ["14.7"])

    # ---- Moran's I (Results 3.2)
    check("Moran I, nearest-store distance", 0.92, mo["nearest_store_km"]["I"], 2, ["0.92"])
    check("Moran I, store count within 5 km", 0.83, mo["store_count_5km"]["I"], 2, ["0.83"])
    check("Moran I, percent Black", 0.66, mo["pct_black"]["I"], 2, ["0.66"])
    for k in mo:
        check(f"Moran pseudo-p, {k}", 0.001, mo[k]["p"], 3)

    # ---- Table 1 and Spearman (Results 3.3)
    t1 = {"Q1": (663, 14.2, 0.68, 81.7), "Q2": (662, 9.2, 0.97, 70.1),
          "Q3": (662, 8.7, 0.98, 64.0), "Q4": (662, 5.5, 1.23, 53.9)}
    for q in R["quartiles"]:
        n, med, mean, none = t1[q["quartile"]]
        check(f"Table 1 {q['quartile']} tracts", n, q["tracts"])
        check(f"Table 1 {q['quartile']} median nearest km", med, q["median_nearest_km"], 1)
        check(f"Table 1 {q['quartile']} mean stores within 5 km", mean, q["mean_stores_5km"], 2)
        check(f"Table 1 {q['quartile']} % with no store", none, q["pct_no_store_5km"], 1)
    check("Abstract: Q4 vs Q1 nearest km", "5.5~km versus 14.2~km", f"{R['quartiles'][3]['median_nearest_km']}~km versus {R['quartiles'][0]['median_nearest_km']}~km",
          tex_strings=["5.5~km versus 14.2~km"])
    check("Abstract: Q4 vs Q1 % no store", "53.9\\% versus 81.7\\%", f"{R['quartiles'][3]['pct_no_store_5km']}\\% versus {R['quartiles'][0]['pct_no_store_5km']}\\%",
          tex_strings=["53.9\\% versus 81.7\\%"])
    check("Spearman, percent Black vs distance", -0.21, sp["pct_black_vs_nearest_km"]["rho"], 2, ["-0.21"])
    check("Spearman, percent Black vs store count", 0.22, sp["pct_black_vs_store_count_5km"]["rho"], 2, ["0.22"])

    # ---- negative binomial and sensitivity checks
    check("NB sample size", 2624, nb["n"], tex_strings=["2{,}624"])
    check("NB IRR percent Black", 1.02, nb["terms"]["pct_black"]["irr"], 2)
    check("NB IRR poverty", 1.02, nb["terms"]["poverty_rate"]["irr"], 2)
    check("NB IRR income per $10k", 1.21, nb["terms"]["inc10k"]["irr"], 2, ["1.21"])
    for k in ("pct_black", "poverty_rate", "inc10k"):
        check(f"NB p < 0.001, {k}", 0.001, nb["terms"][k]["p"], op="lt")
    est = nb["sensitivity_estimated_alpha"]["terms"]
    check("NB (estimated dispersion) IRR percent Black", 1.02, est["pct_black"]["irr"], 2)
    check("NB (estimated dispersion) IRR poverty", 1.02, est["poverty_rate"]["irr"], 2)
    check("NB (estimated dispersion) IRR income", 1.24, est["inc10k"]["irr"], 2, ["1.24 for income"])
    for k in est:
        check(f"NB (estimated dispersion) p < 0.001, {k}", 0.001, est[k]["p"], op="lt")
    for k, v in nb["sensitivity_county_clustered_se"]["terms"].items():
        check(f"NB (county-clustered) p < 0.001, {k}", 0.001, v["p"], op="lt")

    # ---- density quartiles (Results 3.3)
    lo, hi = de[0], de[-1]
    check("lowest-density quartile, % no store", 98.5, lo["pct_no_store_5km"], 1, ["98.5\\%"])
    check("lowest-density quartile, median km", 22.6, lo["median_nearest_km"], 1, ["22.6~km"])
    check("highest-density quartile, % no store", 24.2, hi["pct_no_store_5km"], 1, ["24.2\\%"])
    check("highest-density quartile, median km", 3.1, hi["median_nearest_km"], 1, ["3.1~km"])

    # ---- metros (Table 2, Results 3.4)
    t2 = {  # tracts, median % Black, median nearest, % none, mean stores, Moran I
        "Charlotte": (302, 29.8, 3.2, 22.2, 3.11, 0.79), "Raleigh": (229, 14.3, 3.7, 31.9, 1.75, 0.78),
        "Greensboro": (125, 29.4, 3.0, 29.6, 4.18, 0.70), "Durham": (67, 31.2, 3.6, 29.9, 1.22, 0.61),
        "Fayetteville": (81, 35.9, 5.2, 54.3, 1.33, 0.76)}
    for name, (n, blk, med, none, mean, mi) in t2.items():
        m = metro[name]
        check(f"Table 2 {name} tracts", n, m["tracts"])
        check(f"Table 2 {name} median % Black", blk, m["median_pct_black"], 1)
        check(f"Table 2 {name} median nearest km", med, m["median_nearest_km"], 1)
        check(f"Table 2 {name} % no store", none, m["pct_no_store_5km"], 1)
        check(f"Table 2 {name} mean stores within 5 km", mean, m["mean_stores_5km"], 2)
        check(f"Table 2 {name} Moran I", mi, m["moran_I_distance"], 2)
        check(f"Table 2 {name} pseudo-p", 0.001, m["moran_p_distance"], 3)
    check("Table 2 statewide mean stores within 5 km", 0.97, st["mean_stores_5km"], 2)
    check("Moran range across metros, low", 0.61, R["metro_moran_range"][0], 2, ["0.61 to 0.79"])
    check("Moran range across metros, high", 0.79, R["metro_moran_range"][1], 2)

    # within-metro comparisons quoted in the text: (majority-Black km, other km)
    within = {"Greensboro": (2.4, 3.4), "Raleigh": (3.4, 3.8), "Fayetteville": (4.4, 5.7),
              "Charlotte": (3.5, 3.1), "Durham": (4.3, 3.5)}
    text_form = {"Greensboro": "Greensboro (median 2.4 vs 3.4~km)", "Raleigh": "Raleigh (3.4 vs 3.8~km)",
                 "Fayetteville": "Fayetteville (4.4 vs 5.7~km)", "Charlotte": "Charlotte (3.5 vs 3.1~km)",
                 "Durham": "Durham (4.3 vs 3.5~km)"}
    for name, (maj, oth) in within.items():
        m = metro[name]
        check(f"within-metro {name}: majority-Black vs other (km)", f"{maj} vs {oth}",
              f"{m['nearest_km_majority_black']} vs {m['nearest_km_other']}", tex_strings=[text_form[name]])
    for name in ("Greensboro", "Raleigh", "Fayetteville"):
        check(f"text says majority-Black tracts CLOSER in {name}", True,
              metro[name]["nearest_km_majority_black"] < metro[name]["nearest_km_other"])
    for name in ("Charlotte", "Durham"):
        check(f"text says majority-Black tracts FARTHER in {name}", True,
              metro[name]["nearest_km_majority_black"] > metro[name]["nearest_km_other"])

    # ---- revision analyses (urban/rural adjustment, Moran null benchmark)
    rv = R["revision"]
    nbm = rv["adjusted_models"]["store_count_nb"]
    pb = {k: nbm[k]["terms"]["pct_black"] for k in nbm}
    check("adjusted NB: IRR % Black, density", 1.003, pb["density"]["ratio"], 3, ["1.003 (95\\% CI 0.996 to 1.009)"])
    check("adjusted NB: CI low, density", 0.996, pb["density"]["ratio_lo_clustered"], 3)
    check("adjusted NB: CI high, density", 1.009, pb["density"]["ratio_hi_clustered"], 3)
    check("adjusted NB: IRR % Black, county FE", 0.993, pb["density_county_fe"]["ratio"], 3, ["0.993 (0.987 to 0.998)"])
    check("adjusted NB: CI excludes 1 with county FE", True, pb["density_county_fe"]["ratio_hi_clustered"] < 1)
    check("unadjusted IRR % Black, 3 dp", 1.021, pb["base"]["ratio"], 3, ["from 1.021 to 1.003"])
    check("IRR per 10 points, base", 1.23, pb["base"]["ratio_per_10pp"], 2, ["from 1.23 to 1.03"])
    check("IRR per 10 points, density", 1.03, pb["density"]["ratio_per_10pp"], 2)
    check("IRR per unit log density", 3.34, nbm["density"]["terms"]["log_density"]["ratio"], 2, ["3.34"])
    for k in ("poverty_rate", "inc10k"):
        t = nbm["density"]["terms"][k]
        check(f"density model: {k} CI spans 1 (text: lost association)", True, t["ratio_lo_clustered"] < 1 < t["ratio_hi_clustered"])
    check("density model: % Black CI spans 1", True, pb["density"]["ratio_lo_clustered"] < 1 < pb["density"]["ratio_hi_clustered"])
    check("residual Moran I, county FE model", 0.38, nbm["density_county_fe"]["residual_moran_I"], 2, ["residual Moran's~$I$ was 0.38"])
    dist = rv["adjusted_models"]["log_nearest_km_ols"]
    check("distance, % per 10 points, base", -13.1, dist["base"]["pct_change_per_10pp_black"], 1, ["13.1\\% shorter"])
    check("distance, % per 10 points, density", -2.4, dist["density"]["pct_change_per_10pp_black"], 1, ["was 2.4\\%"])
    check("distance, density model not significant", True, dist["density"]["terms"]["pct_black"]["p_county_clustered"] > 0.05)
    check("distance, % per 10 points, county FE", 1.5, dist["density_county_fe"]["pct_change_per_10pp_black"], 1, ["1.5\\% longer"])
    check("Spearman % Black vs log density", 0.28, rv["adjusted_models"]["spearman_pct_black_vs_log_density"], 2, ["\\rho = 0.28"])
    md = rv["median_density_by_black_quartile"]
    check("median density, lowest % Black quartile", 108, md["Q1"], 0, ["median density 108 persons"])
    check("median density, highest % Black quartile", 634, md["Q4"], 0, ["634 in the highest"])
    wd = {(r["density_quartile"], r["black_quartile"]): r["pct_no_store_5km"] for r in rv["race_within_density"]}
    check("within density D3: Q4 % none", 51.1, wd[("D3", "Q4")], 1, ["51.1\\%"])
    check("within density D3: Q1 % none", 65.9, wd[("D3", "Q1")], 1, ["65.9\\%"])
    check("within density D4: Q4 % none", 28.8, wd[("D4 highest", "Q4")], 1, ["28.8\\%"])
    check("within density D4: Q1 % none", 15.5, wd[("D4 highest", "Q1")], 1, ["15.5\\%"])
    nul = rv["moran_null"]["null"]
    check("null draws", 200, rv["moran_null"]["draws"], tex_strings=["200 times"])
    check("null uniform, mean I distance", 0.80, nul["uniform"]["I_distance"]["mean"], 2, ["0.80 for distance"])
    pw_ = nul["population_weighted"]
    check("null pop-weighted, mean I distance", 0.88, pw_["I_distance"]["mean"], 2, ["mean 0.88"])
    check("null pop-weighted, I distance 95% low", 0.84, pw_["I_distance"]["lo95"], 2, ["0.84 to 0.93"])
    check("null pop-weighted, I distance 95% high", 0.93, pw_["I_distance"]["hi95"], 2)
    check("null pop-weighted, mean I count", 0.74, pw_["I_count"]["mean"], 2, ["mean 0.74"])
    check("null pop-weighted, I count 95% low", 0.67, pw_["I_count"]["lo95"], 2, ["0.67 to 0.80"])
    check("null pop-weighted, I count 95% high", 0.80, pw_["I_count"]["hi95"], 2)
    check("observed I count above null range", True, R["moran"]["store_count_5km"]["I"] > pw_["I_count"]["hi95"])
    check("null pop-weighted, % no store", 66.3, pw_["pct_no_store_5km"]["mean"], 1, ["66.3\\%"])

    # ---- stores per resident (offset models) and field verification
    pc = rv["per_capita_models"]
    check("stores inside tracts", 183, pc["stores_matched"], tex_strings=["183 stores in\n127 tracts"])
    check("tracts with a store", 127, pc["tracts_with_store"])
    check("stores per 10,000 residents", 0.18, pc["stores_per_10k_residents"], 2, ["0.18 stores per 10{,}000"])
    pm = {k: v["terms"]["pct_black"] for k, v in pc["models"].items()}
    check("per-resident RR, base", 1.007, pm["base"]["ratio"], 3, ["1.007 per percentage point"])
    check("per-resident RR CI, base", "0.997 to 1.017",
          f"{pm['base']['ratio_lo_clustered']:.3f} to {pm['base']['ratio_hi_clustered']:.3f}", tex_strings=["0.997 to 1.017"])
    check("per-resident RR, density", "0.995 (0.984 to 1.005)",
          f"{pm['density']['ratio']:.3f} ({pm['density']['ratio_lo_clustered']:.3f} to {pm['density']['ratio_hi_clustered']:.3f})",
          tex_strings=["0.995 (0.984 to 1.005)"])
    check("per-resident RR, county FE", "0.986 (0.973 to 1.000)",
          f"{pm['density_county_fe']['ratio']:.3f} ({pm['density_county_fe']['ratio_lo_clustered']:.3f} to {pm['density_county_fe']['ratio_hi_clustered']:.3f})",
          tex_strings=["0.986 (0.973 to 1.000)"])
    check("per-resident RR, base CI spans 1", True, pm["base"]["ratio_lo_clustered"] < 1 < pm["base"]["ratio_hi_clustered"])
    check("per-resident RR, estimated dispersion", 0.995, pc["density_estimated_alpha"]["irr_pct_black"], 3)
    vs = rv["verified_store"]
    check("verified store found in extract", True, vs["found"])
    check("verified store tract % Black", 24.5, vs["tract_pct_black"], 1, ["24.5\\% Black"])
    check("verified store: nearest for tracts", 29, vs["nearest_store_for_tracts"], tex_strings=["nearest store for 29 tracts"])
    check("verified store: population served", 112600, vs["nearest_store_for_population"], tex_strings=["112{,}600 residents"])
    check("verified store: Durham and Orange counties", ["063", "135"], vs["nearest_store_for_counties"], tex_strings=["Durham and Orange counties"])

    # ---- social vulnerability (CDC/ATSDR SVI 2022)
    sv = rv["svi"]
    check("SVI: every tract matched", 0, sv["tracts_unmatched"], tex_strings=["Every analyzed tract matched an SVI record"])
    def ci2(v):
        return f"{v['ratio']:.2f} ({v['lo']:.2f} to {v['hi']:.2f})"
    c5, pr = sv["count_5km"], sv["per_resident"]
    check("SVI 5 km count, unadjusted", "0.96 (95\\% CI 0.89 to 1.04)",
          f"{c5['base']['ratio']:.2f} (95\\% CI {c5['base']['lo']:.2f} to {c5['base']['hi']:.2f})",
          tex_strings=["0.96 (95\\% CI 0.89 to 1.04)"])
    check("SVI 5 km count, density", "0.97 (0.93 to 1.02)", ci2(c5["density"]), tex_strings=["0.97 (0.93 to 1.02)"])
    check("SVI 5 km count, county FE", "0.97 (0.92 to 1.02)", ci2(c5["density_county_fe"]), tex_strings=["0.97\n(0.92 to 1.02)"])
    check("SVI per resident, unadjusted", "1.04 (0.95 to 1.14)", ci2(pr["base"]), tex_strings=["1.04 (0.95 to\n1.14)"])
    check("SVI per resident, density", "1.04 (0.96 to 1.14)", ci2(pr["density"]), tex_strings=["1.04 (0.96 to 1.14)"])
    check("SVI per resident, county FE", "1.03 (0.93 to 1.13)", ci2(pr["density_county_fe"]), tex_strings=["1.03 (0.93 to 1.13)"])
    for key in ("count_5km", "per_resident"):
        for name, v in sv[key].items():
            check(f"SVI {key} {name}: CI spans 1 (text: no association)", True, v["lo"] < 1 < v["hi"])
    check("SVI vs log density, Spearman", -0.02, sv["spearman_svi_vs_log_density"], 2, ["\\rho = -0.02"])
    sq = {q["svi_quartile"]: q for q in sv["quartiles"]}
    check("SVI Q1 median density", 361, sq["Q1"]["median_density"], 0, ["median 361 and 399"])
    check("SVI Q4 median density", 399, sq["Q4"]["median_density"], 0)
    check("SVI Q1 and Q4 are the two densest quartiles", True,
          min(sq["Q1"]["median_density"], sq["Q4"]["median_density"]) > max(sq["Q2"]["median_density"], sq["Q3"]["median_density"]))
    check("SVI Q1 % no store", 65.5, sq["Q1"]["pct_no_store_5km"], 1, ["(65.5\\% and 64.5\\%)"])
    check("SVI Q4 % no store", 64.5, sq["Q4"]["pct_no_store_5km"], 1)

    # ---- store type (hair-adhesive retail)
    st = rv["store_type"]
    check("adhesive retail store count", 42, st["counts_in_state"]["hair-adhesive retail"], tex_strings=["The 42 hair-adhesive retail stores"])
    check("national chain count", 63, st["counts_in_state"]["national chain"], tex_strings=["CosmoProf, which carry some adhesives within a general beauty range; 63"])
    check("not adhesive retail count", 78, st["counts_in_state"]["not adhesive retail"], tex_strings=["Sephora; 78"])
    mb = st["median_tract_pct_black_by_class"]
    check("median tract % Black, adhesive", 37.6, mb["hair-adhesive retail"], 1, ["median of 37.6\\%"])
    check("median tract % Black, chains", 20.0, mb["national chain"], 1, ["against 20.0\\% for national chains"])
    check("median tract % Black, not adhesive", 12.4, mb["not adhesive retail"], 1, ["12.4\\% for cosmetics"])
    ad = st["adhesive"]
    check("adhesive: % tracts none within 5 km", 87.0, ad["pct_no_store_5km"], 1, ["87.0\\% of tracts had none"])
    check("adhesive: median distance", 23.6, ad["median_nearest_km"], 1, ["median distance 23.6~km"])
    aq = {q["quartile"]: q for q in ad["quartiles"]}
    check("adhesive Q4 median km", 13.0, aq["Q4"]["median_nearest_km"], 1, ["13.0~km in the highest"])
    check("adhesive Q1 median km", 49.7, aq["Q1"]["median_nearest_km"], 1, ["49.7~km in the lowest"])
    check("adhesive Q4 % none", 74.4, aq["Q4"]["pct_no_store_5km"], 1, ["74.4\\% against 96.8\\%"])
    check("adhesive Q1 % none", 96.8, aq["Q1"]["pct_no_store_5km"], 1)
    def p10(t):
        return f"{t['ratio']**10:.2f} ({t['ratio_lo_clustered']**10:.2f} to {t['ratio_hi_clustered']**10:.2f})"
    dm = ad["models"]["density"]
    check("adhesive % Black, 5 km, density", "1.16 (95\\% CI\n1.08 to 1.25)", f"{dm['count_5km']['ratio']**10:.2f} (95\\% CI\n{dm['count_5km']['ratio_lo_clustered']**10:.2f} to {dm['count_5km']['ratio_hi_clustered']**10:.2f})",
          tex_strings=["1.16 (95\\% CI\n1.08 to 1.25)"])
    check("adhesive % Black, per resident, density", "1.19 (1.09 to 1.29)", p10(dm["per_resident"]), tex_strings=["1.19 (1.09 to 1.29)"])
    dd = dm["log_distance_pct_per_10pp"]
    check("adhesive distance, density", "15.1% closer (9.2 to 20.6)", f"{-dd['est']:.1f}% closer ({-dd['hi']:.1f} to {-dd['lo']:.1f})", tex_strings=["15.1\\% closer (9.2\\% to 20.6\\%)"])
    fe = ad["models"]["density_county_fe"]
    check("adhesive % Black within county", "1.03 and 1.08", f"{fe['count_5km']['ratio']**10:.2f} and {fe['per_resident']['ratio']**10:.2f}", tex_strings=["(1.03 and 1.08)"])
    check("adhesive % Black within county, CIs span 1", True, all(fe[k]["ratio_lo_clustered"] < 1 < fe[k]["ratio_hi_clustered"] for k in ("count_5km", "per_resident")))
    sv_ = ad["svi"]
    def c2(v):
        return f"{v['ratio']:.2f} ({v['lo']:.2f} to {v['hi']:.2f})"
    check("adhesive SVI per resident, density", "1.34 (1.20 to 1.49)", c2(sv_["density"]["per_resident"]), tex_strings=["1.34 (1.20 to 1.49)"])
    check("adhesive SVI per resident, county FE", "1.31 (1.19 to 1.44)", c2(sv_["density_county_fe"]["per_resident"]), tex_strings=["1.31 (1.19 to\n1.44)", "1.31 times as many stores per resident"])
    check("adhesive SVI 5 km, density", 1.11, sv_["density"]["count_5km"]["ratio"], 2, ["by 1.11 in both models"])
    check("adhesive SVI 5 km, county FE", 1.11, sv_["density_county_fe"]["count_5km"]["ratio"], 2)
    rb = ad["svi_robustness"]
    check("theme 1 within county", "1.29 (1.20 to 1.38)", c2(rb["themes"]["RPL_THEME1"]["density_county_fe"]), tex_strings=["1.29, 1.20 to 1.38"])
    check("theme 3 within county", "1.33 (1.17 to 1.50)", c2(rb["themes"]["RPL_THEME3"]["density_county_fe"]), tex_strings=["1.33, 1.17 to 1.50"])
    check("every theme positive within county (CI above 1)", True, all(v["density_county_fe"]["lo"] > 1 for v in rb["themes"].values()))
    check("joint SVI", "1.26 (1.08 to 1.48)", c2(rb["joint"]["svi10"]), tex_strings=["1.26 (1.08 to 1.48)"])
    check("joint % Black", "1.14 per 10 points (0.99 to\n1.31)", f"{rb['joint']['pct_black_per_10pp']['ratio']:.2f} per 10 points ({rb['joint']['pct_black_per_10pp']['lo']:.2f} to\n{rb['joint']['pct_black_per_10pp']['hi']:.2f})",
          tex_strings=["1.14 per 10 points (0.99 to\n1.31)"])
    check("residual Moran, adhesive SVI model", -0.006, rb["residual_moran_I"], 3, ["Moran's~$I = -0.006$"])
    check("leave-one-county-out range", "1.31 and 1.40", f"{rb['leave_one_county_out']['min']:.2f} and {rb['leave_one_county_out']['max']:.2f}",
          tex_strings=["between 1.31 and 1.40", "between\n1.31 and 1.40"])
    ac = st["adhesive_plus_chains"]
    check("adhesive + chains store count", 105, ac["stores_in_state"], tex_strings=["105 stores combined"])
    check("adhesive + chains % Black density ratios", "1.06 and 1.01",
          f"{ac['models']['density']['count_5km']['ratio']**10:.2f} and {ac['models']['density']['per_resident']['ratio']**10:.2f}",
          tex_strings=["were 1.06 for\nstores within 5~km and 1.01"])
    check("adhesive + chains SVI per resident, density", "1.14 (1.07 to 1.22)", c2(ac["svi"]["density"]["per_resident"]), tex_strings=["1.14 (1.07 to 1.22)"])
    check("abstract: adhesive % Black density 1.19", 1.19, dm["per_resident"]["ratio"] ** 10, 2, ["(1.19 per 10 points)"])

    # ---- tables in the .tex equal the generated rows
    for fname, label in (("table1_quartiles_rows.tex", "Table 1"), ("table2_metros_rows.tex", "Table 2"),
                         ("table3_adjusted_models_rows.tex", "Table 3"),
                         ("table4_store_type_rows.tex", "Table 4")):
        for line in (args.results.parent / "tables" / fname).read_text().strip().split("\n"):
            rows.append((squash(line) in tex, f"{label} row in manuscript matches generated row", squash(line)[:60], "present" if squash(line) in tex else "ABSENT"))

    # ---- style rule: no en or em dashes in the manuscript text
    body = strip_comments(raw_tex)
    rows.append(("--" not in body, "no LaTeX en/em dashes (-- or ---) in manuscript", "none", "none" if "--" not in body else "FOUND"))
    rows.append((not re.search("[–—]", body), "no unicode en/em dashes in manuscript", "none", "none" if not re.search("[–—]", body) else "FOUND"))

    # ---- no leftover drafting markers, even inside comments
    markers = re.findall(r"\b(?:CONFIRM|TODO|TBD|FIXME)\b", raw_tex)   # upper case only, so "confirmed" is fine
    markers += re.findall(r"revision priority", raw_tex, flags=re.I)
    rows.append((not markers, "no drafting markers (CONFIRM, TODO, TBD, FIXME) in manuscript", "none", "none" if not markers else markers))

    # ---- report
    width = max(len(r[1]) for r in rows)
    failed = [r for r in rows if not r[0]]
    for ok, where, paper, got in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {where:<{width}}  paper={paper!s:<28} computed={got}")
    print(f"\n{len(rows) - len(failed)} of {len(rows)} checks passed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
