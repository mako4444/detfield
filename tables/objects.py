"""Tables and comparisons of Sections 3.7, 3.10 and 3.11.5 from the CSVs of scripts/eval_objects.py.

Every cell is the mean over objects of the per-object mean. Differences are
paired by object, with a bootstrap over objects (4,000 resamples, seed 0).

  python tables/objects.py hit     results/objects_hit.csv
  python tables/objects.py loc     results/objects_loc.csv
  python tables/objects.py d2net   results/objects_loc_d2net.csv
  python tables/objects.py tuned   results/objects_hit.csv results/objects_loc.csv results/objects_harris_hit.csv results/objects_harris_loc.csv
  python tables/objects.py features results/objects_hit.csv results/objects_loc.csv results/objects_nofeat_hit.csv results/objects_nofeat_loc.csv
"""
import sys

import numpy as np
import pandas as pd

NAMES = {"ref_oracle": "Reference oracle", "baked_target": "Baked target", "detfield": r"\textbf{DetField}",
         "harris3d": "Harris-3D", "iss": "ISS", "fps": "FPS", "keygrid": "Key-Grid", "d3feat": "D3Feat",
         "random": "Random", "ukpgan": "UKPGAN", "sc3k": "SC3K", "usip": "USIP"}
REFERENCES = ["ref_oracle", "baked_target"]
HIT_K, LOC_K = [32, 16, 8], [1024, 512, 256, 128, 64]


def per_object(d, metric):
    return d.groupby(["method", "K", "model"])[metric].mean()


def paired(pm, a, b, k, rng):
    x, y = pm[a][k], pm[b][k]
    c = x.index.intersection(y.index)
    z = (x[c] - y[c]).dropna().to_numpy() * 100
    bs = z[rng.integers(0, len(z), (4000, len(z)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return z.mean(), lo, hi


def fmt(t):
    return "{:+.1f} [{:+.1f},{:+.1f}]{}".format(*t, "*" if t[1] > 0 or t[2] < 0 else "")


def table(d, metric, Ks, drop=()):
    d = d[~d.method.isin(drop)]
    pm = per_object(d, metric)
    cell = {(m, k): 100 * pm[m][k].mean() for m in d.method.unique() for k in Ks}
    refs = [m for m in REFERENCES if m in set(d.method)]
    others = sorted([m for m in d.method.unique() if m not in REFERENCES], key=lambda m: -cell[(m, Ks[0])])
    lines = [r"\begin{tabular}{l" + "c" * len(Ks) + "}", r"\toprule",
             "Method & " + " & ".join(f"$K{{=}}{k}$" if i == 0 else f"${k}$" for i, k in enumerate(Ks)) + r" \\",
             r"\midrule"]
    lines += [NAMES[m] + " & " + " & ".join(f"{cell[(m, k)]:.1f}" for k in Ks) + r" \\" for m in refs]
    if refs:
        lines.append(r"\midrule")
    for m in others:
        lines.append(NAMES.get(m, m) + " & " + " & ".join(
            (r"\textbf{%.1f}" if m == "detfield" else "%.1f") % cell[(m, k)] for k in Ks) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    print("\n".join(lines))
    return pm


def margins(pm, Ks, others):
    rng = np.random.default_rng(0)
    print("DetField - X (paired by object):")
    for m in others:
        print(f"  {m:13s}", "  ".join(fmt(paired(pm, "detfield", m, k, rng)) for k in Ks))


def main():
    what, files = sys.argv[1], sys.argv[2:]
    if what in ("hit", "loc", "d2net"):
        d = pd.read_csv(files[0])
        metric, Ks = ("snap_rate", HIT_K) if what == "hit" else ("ok", LOC_K)
        # The reference oracle selects detections of the reference view, so its hit rate is 100% by construction.
        pm = table(d, metric, Ks, drop=("ref_oracle",) if what == "hit" else ())
        margins(pm, Ks, [m for m in sorted(set(d.method)) if m != "detfield" and not (what == "hit" and m == "ref_oracle")])
        if what == "hit":
            cell = {(m, k): 100 * pm[m][k].mean() for m in set(d.method) - {"ref_oracle"} for k in Ks}
            learned = [m for m in ("usip", "ukpgan", "d3feat", "sc3k", "keygrid") if m in set(d.method)]
            dv = max(abs(cell[(m, k)] - cell[("random", k)]) for m in learned for k in Ks)
            print(f"largest |learned - random| hit rate: {dv:.2f}")
    elif what == "tuned":
        for f_ours, f_h, metric, Ks in ((files[0], files[2], "snap_rate", HIT_K), (files[1], files[3], "ok", LOC_K)):
            d = pd.concat([pd.read_csv(f_ours).query("method == 'detfield'"), pd.read_csv(f_h).query("method != 'detfield'")])
            pm = per_object(d, metric)
            rng = np.random.default_rng(0)
            harris = sorted(m for m in set(d.method) if m.startswith("h") and m != "detfield")
            print(f"{metric}: Harris-3D variants (mean over objects, %)")
            for k in Ks:
                best = max(harris, key=lambda m: pm[m][k].mean())
                print(f"  K={k}: " + "  ".join(f"{m} {100 * pm[m][k].mean():.1f}" for m in harris)
                      + f" | best {best}, DetField - best {fmt(paired(pm, 'detfield', best, k, rng))}")
    elif what == "features":
        for f_a, f_b, metric, Ks in ((files[0], files[2], "snap_rate", HIT_K), (files[1], files[3], "ok", LOC_K)):
            d = pd.concat([pd.read_csv(f_a).query("method == 'detfield'"),
                           pd.read_csv(f_b).query("method == 'detfield'").assign(method="no_features")])
            pm = per_object(d, metric)
            rng = np.random.default_rng(0)
            print(f"{metric}: with - without per-query features: "
                  + "  ".join(f"K={k} {fmt(paired(pm, 'detfield', 'no_features', k, rng))}" for k in Ks))


if __name__ == "__main__":
    main()
