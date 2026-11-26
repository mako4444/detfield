"""Tables and comparisons of Sections 3.8 and 3.11 from the per-crop CSVs of scripts/eval_scenes.py.

A frame pair counts as a success at (R degrees, t meters) when e_R < R and e_t < t
(no pose counts as a failure). Each frame pair is averaged over K in {64, 80, 96};
differences are paired by frame pair, with a bootstrap over crops (20,000 resamples, seed 0).

  python tables/scenes.py main     results/scenes
  python tables/scenes.py tuned    results/scenes results/scenes_harris
  python tables/scenes.py pose     results/scenes
  python tables/scenes.py ablation results/ablation
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THR = [("strict", 5, 0.05), ("primary", 5, 0.10), ("loose", 10, 0.25)]
NAMES = {"detfield": r"\textbf{DetField}", "harris3d": "Harris-3D", "d3feat": "D3Feat", "sc3k": "SC3K", "iss": "ISS",
         "usip": "USIP", "keygrid": "Key-Grid", "ukpgan": "UKPGAN", "random": "Random"}
ABLATION = [("noq", "Features to the encoder only, no skip path"), ("nofeat", "No geometric features"),
            ("hin", "Harris-3D responses in place of the invariants"), ("hinr", "... and the rendered target"),
            ("rend", "Rendered target in its place"), ("prior", "Plus a Harris-3D prior"),
            ("single", "Single pass, no averaging"), ("harris3d", "Reference: Harris-3D baseline")]


def load(*dirs):
    d = pd.concat([pd.read_csv(f) for x in dirs for f in sorted(Path(x).glob("*.csv"))])
    d = d.drop_duplicates(["crop", "method", "K", "ref", "qry"])
    return d.assign(e_R=d.e_R.fillna(999), e_t=d.e_t.fillna(999))


def pivot(d, value):
    return d.assign(v=value).pivot_table(index=["crop", "ref", "qry"], columns="method", values="v", aggfunc="mean")


def success(d, R, t):
    return pivot(d, ((d.e_R < R) & (d.e_t < t)) * 100.0)


def boot(piv, a, b, idx, crops):
    x = (piv[a] - piv[b]).dropna()
    g = x.groupby(level=0).agg(["sum", "count"]).reindex(crops).fillna(0)
    bs = g["sum"].values[idx].sum(1) / np.maximum(g["count"].values[idx].sum(1), 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return x.mean(), lo, hi


def fmt(t):
    return "{:+.1f} [{:+.1f},{:+.1f}]{}".format(*t, "*" if t[1] > 0 or t[2] < 0 else "")


def main():
    what, dirs = sys.argv[1], sys.argv[2:]
    d = load(*dirs)
    crops = sorted(d.crop.unique())
    idx = np.random.default_rng(0).integers(0, len(crops), (20000, len(crops)))
    if what == "main":
        cols = {n: success(d, R, t) for n, R, t in THR}
        cols["hit"] = pivot(d, d.snap_rate * 100.0)
        ms = [m for m in NAMES if m in cols["primary"]]
        order = sorted([m for m in ms if m != "random"], key=lambda m: -cols["primary"][m].mean()) + ["random"]
        print(r"\begin{tabular}{lcccc}" + "\n" + r"\toprule" + "\n"
              r"Method & $5^\circ$, $5$\,cm & $5^\circ$, $10$\,cm & $10^\circ$, $25$\,cm & Hit rate \\" + "\n" + r"\midrule")
        for m in order:
            if m == "random":
                print(r"\midrule")
            print(NAMES[m] + " & " + " & ".join(
                (r"\textbf{%.1f}" if m == "detfield" else "%.1f") % cols[c][m].mean()
                for c in ("strict", "primary", "loose", "hit")) + r" \\")
        print(r"\bottomrule" + "\n" + r"\end{tabular}")
        print(f"{len(crops)} crops, {len(cols['primary'])} frame pairs")
        for m in order[1:]:
            print(f"DetField - {m:9s}", "  ".join(fmt(boot(cols[c], "detfield", m, idx, crops))
                                                  for c in ("strict", "primary", "loose", "hit")))
    elif what == "tuned":
        cols = {n: success(d, R, t) for n, R, t in THR}
        harris = [m for m in cols["primary"] if m.startswith("h") and m != "detfield"]
        for m in harris:
            print(f"{m:10s} " + "  ".join(f"{n} {cols[n][m].mean():.2f}" for n, _, _ in THR))
        best = max(harris, key=lambda m: cols["primary"][m].mean())
        print(f"best: {best}; DetField - {best}:", "  ".join(f"{n} {fmt(boot(cols[n], 'detfield', best, idx, crops))}"
                                                     for n, _, _ in THR))
    elif what == "pose":
        d = load(*dirs)
        d = d[d.K == 80]
        raw = pd.concat([pd.read_csv(f) for x in dirs for f in sorted(Path(x).glob("*.csv"))]).query("K == 80")
        for m in ("detfield", "harris3d"):
            r = raw[raw.method == m]
            print(f"{m}: no pose in {int(r.e_t.isna().sum())} of {len(r)} frame pairs")
        for fill_t, fill_R in ((10.0, 180.0), (1.0, 30.0)):
            x = raw.assign(e_t=raw.e_t.fillna(fill_t), e_R=raw.e_R.fillna(fill_R))
            out = []
            for c, v in (("translation", np.log10(np.clip(x.e_t, 1e-3, None))), ("rotation", np.log10(np.clip(x.e_R, 1e-2, None)))):
                piv = pivot(x, v)
                mean, lo, hi = boot(piv, "detfield", "harris3d", idx, crops)
                out.append(f"{c} x{10 ** mean:.2f} [{10 ** lo:.2f},{10 ** hi:.2f}]")
            print(f"failures as {fill_t} m, {fill_R} deg: geometric-mean ratio DetField / Harris-3D: " + ", ".join(out))
    elif what == "ablation":
        piv = success(d, 5, 0.10)
        print(f"Full model: {piv['full'].mean():.1f}")
        for m, name in ABLATION:
            if m in piv:
                mean, lo, hi = boot(piv, m, "full", idx, crops)
                print(f"{name:50s} {piv[m].mean():5.1f}  {mean:+.1f} [{lo:+.1f},{hi:+.1f}]{'*' if lo > 0 or hi < 0 else ''}")
        print("encoder only - Harris-3D:", fmt(boot(piv, "noq", "harris3d", idx, crops)))
        print("single pass - Harris-3D:", fmt(boot(piv, "single", "harris3d", idx, crops)))


if __name__ == "__main__":
    main()
