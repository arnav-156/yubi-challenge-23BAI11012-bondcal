"""Independent, paired check of two models on the held-out TEST rows (reporting only).

Usage: uv run python scripts/compare_test.py BASE.npz CANDIDATE.npz [OUT_JSON]
Each npz is a row-level prediction file for the full-profile test split (bond, y, w, tier,
point, lo/hi 80/95, slice columns). Metrics are recomputed here from the raw predictions, not
read from metrics.json. Differences use a paired bootstrap over whole bonds (2,000 resamples):
both models are scored on the same resampled bonds, so bond-level correlation is respected.
"""

from __future__ import annotations

import json
import sys

import numpy as np

REPS = 2000


def load(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def per_row(d):
    y = d["y"]
    out = {"abs_w": d["w"] * np.abs(y - d["point"]), "abs": np.abs(y - d["point"])}
    for lv in (80, 95):
        lo, hi, a = d[f"lo{lv}"], d[f"hi{lv}"], 1 - lv / 100
        out[f"hit{lv}"] = ((y >= lo) & (y <= hi)).astype(float)
        out[f"wink{lv}"] = (hi - lo) + (2 / a) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
        out[f"width{lv}"] = hi - lo
    return out


def boot_counts(bonds, m, seed=0):
    _, inv = np.unique(bonds[m], return_inverse=True)
    nb = inv.max() + 1
    c = np.random.default_rng(seed).multinomial(nb, np.full(nb, 1 / nb), size=REPS)
    return inv, c


def ratio_ci(inv, c, num, den):
    s_num, s_den = np.bincount(inv, num), np.bincount(inv, den)
    r = (c @ s_num) / (c @ s_den)
    return [round(float(x), 4) for x in np.quantile(r, [0.025, 0.975])]


def main(base_p, cand_p, out=None):
    a, b = load(base_p), load(cand_p)
    for k in ("bond", "y", "w"):
        assert np.array_equal(a[k], b[k]), f"{k} differs: not the same test rows"
    ra, rb = per_row(a), per_row(b)
    ok = np.isfinite(a["point"]) & np.isfinite(b["point"])
    bonds, w = a["bond"], a["w"]
    rep = {"rows": int(ok.sum()), "bonds": int(np.unique(bonds[ok]).size), "same_rows_asserted": True}

    groups = {
        "all": ok,
        **{f"T{t}": ok & (a["tier"] == t) for t in (1, 2, 3) if (ok & (a["tier"] == t)).any()},
    }
    rep["paired"] = {}
    for g, m in groups.items():
        inv, c = boot_counts(bonds, m)
        one = np.ones(m.sum())
        r = {
            "wmae": [
                round(float(ra["abs_w"][m].sum() / w[m].sum()), 4),
                round(float(rb["abs_w"][m].sum() / w[m].sum()), 4),
            ],
            "wmae_diff_ci": ratio_ci(inv, c, rb["abs_w"][m] - ra["abs_w"][m], w[m]),
        }
        for lv in (80, 95):
            r[f"coverage{lv}"] = [
                round(float(ra[f"hit{lv}"][m].mean()), 4),
                round(float(rb[f"hit{lv}"][m].mean()), 4),
            ]
            r[f"winkler{lv}"] = [
                round(float(ra[f"wink{lv}"][m].mean()), 4),
                round(float(rb[f"wink{lv}"][m].mean()), 4),
            ]
            r[f"winkler{lv}_diff_ci"] = ratio_ci(inv, c, rb[f"wink{lv}"][m] - ra[f"wink{lv}"][m], one)
            r[f"coverage{lv}_cand_ci"] = ratio_ci(inv, c, rb[f"hit{lv}"][m], one)
        rep["paired"][g] = r

    def bucket(v, edges, labels):
        return np.array(labels)[np.digitize(v, edges)]

    slices = {
        "maturity": bucket(a["ttm"], [2, 5, 10, 20], ["0-2", "2-5", "5-10", "10-20", "20+"]),
        "coupon": bucket(a["coupon"], [3, 5, 7, 9], ["<=3", "3-5", "5-7", "7-9", ">9"]),
        "callable": a["callable"].astype(int).astype(str),
        "trade_type": np.select([a["ttype"] == 3, a["ttype"] == 2], ["buy", "sell"], "dealer"),
        "ood_cand": b["ood"].astype(int).astype(str),
    }
    rep["slices"] = {}
    for name, key in slices.items():
        for g in np.unique(key):
            m = ok & (key == g)
            inv, c = boot_counts(bonds, m)
            one = np.ones(m.sum())
            rep["slices"][f"{name}={g}"] = {
                "rows": int(m.sum()),
                "bonds": int(inv.max() + 1),
                **{
                    f"cov{lv}": [
                        round(float(ra[f"hit{lv}"][m].mean()), 4),
                        round(float(rb[f"hit{lv}"][m].mean()), 4),
                        ratio_ci(inv, c, rb[f"hit{lv}"][m], one),
                    ]
                    for lv in (80, 95)
                },
                "winkler95_diff_ci": ratio_ci(inv, c, rb["wink95"][m] - ra["wink95"][m], one),
            }

    # evidence grades of the candidate: do they separate difficulty? (bond-bootstrap CIs)
    if "evidence" in b and set(np.unique(b["evidence"])) - {"None"}:
        rep["evidence"] = {}
        for g in ("strong", "moderate", "weak"):
            m = ok & (b["evidence"] == g)
            inv, c = boot_counts(bonds, m)
            one = np.ones(m.sum())
            rep["evidence"][g] = {
                "share": round(float(m.mean()), 4),
                "mae": round(float(rb["abs"][m].mean()), 4),
                "mae_ci": ratio_ci(inv, c, rb["abs"][m], one),
                "wmae": round(float(rb["abs_w"][m].sum() / w[m].sum()), 4),
                "cov80": round(float(rb["hit80"][m].mean()), 4),
                "cov80_ci": ratio_ci(inv, c, rb["hit80"][m], one),
                "cov95": round(float(rb["hit95"][m].mean()), 4),
                "cov95_ci": ratio_ci(inv, c, rb["hit95"][m], one),
            }
    print(json.dumps(rep, indent=1))
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
