"""Results of Section 3.9 (sparse maps).

  python tables/sparse.py objects_test  test   results/sparse_objects/test_*.csv
  python tables/sparse.py objects_test  heldout results/sparse_objects/heldout_*.csv
      registered test: DetField - Harris-3D averaged over h in {0.02, 0.03, 0.04} and K in {32, 64, 128, 256},
      with the neighborhood of Harris-3D fixed beforehand (bootstrap over objects, 20,000 resamples)
  python tables/sparse.py objects_figure out.pdf results/sparse_objects/*.csv
      success against the spacing h; Harris-3D, continuous Harris-3D and ISS take their best
      setting at each spacing (bootstrap over objects, 5,000 resamples)
  python tables/sparse.py scenes results/sparse_scenes
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KNN = {"test": {0.02: 16, 0.03: 16, 0.04: 8}, "heldout": {0.02: 8, 0.03: 8, 0.04: 8}}


def load_objects(files):
    d = pd.concat([pd.read_csv(f) for f in files if Path(f).stat().st_size])
    d = d.drop_duplicates(["obj", "s", "K", "method", "ref", "query"])
    return d.assign(y=100.0 * ((d.e_R.fillna(999) < 10) & (d.e_t.fillna(999) < 0.05)))


def boot(piv, a, b, units, idx, level):
    x = (piv[a] - piv[b]).dropna()
    g = x.groupby(level=level).agg(["sum", "count"]).reindex(units).fillna(0)
    bs = g["sum"].values[idx].sum(1) / np.maximum(g["count"].values[idx].sum(1), 1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return x.mean(), lo, hi


def objects_test(which, files):
    d = load_objects(files)
    objs = sorted(d.obj.unique())
    idx = np.random.default_rng(0).integers(0, len(objs), (20000, len(objs)))
    piv = d.pivot_table(index=["obj", "s", "K", "ref", "query"], columns="method", values="y")
    s_lv = piv.index.get_level_values("s")
    piv["harris"] = np.select([np.isclose(s_lv, s) for s in KNN[which]], [piv[f"harris_k{k}"] for k in KNN[which].values()])
    print(piv.groupby(level=["s", "K"]).mean().round(1)[["detfield", "harris", "random"]].to_string())
    print(f"{len(objs)} objects; DetField - Harris-3D over the 12 cells: "
          "{:+.2f} [{:+.2f},{:+.2f}]".format(*boot(piv, "detfield", "harris", objs, idx, "obj")))


def objects_figure(out, files):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = load_objects(files)
    d = d[d.method.isin(["detfield", "random"]) | d.method.str.match(r"^(harris_k|charris_k|iss_r)")]
    units = sorted(d.obj.unique())
    idx = np.random.default_rng(0).integers(0, len(units), (5000, len(units)))
    fams = {"harris": "harris_k", "charris": "charris_k", "iss": "iss_r"}
    res = {}
    for s, g in sorted(d.groupby("s")):
        piv = g.pivot_table(index=["obj", "K", "ref", "query"], columns="method", values="y")
        cols = {"detfield": "detfield", "random": "random"}
        for f, p in fams.items():
            cand = [c for c in piv.columns if c.startswith(p)]
            cols[f] = max(cand, key=lambda c: piv[c].mean())
        for ent, col in cols.items():
            x = piv[col].dropna()
            gg = x.groupby(level=0).agg(["sum", "count"]).reindex(units).fillna(0)
            bs = gg["sum"].values[idx].sum(1) / np.maximum(gg["count"].values[idx].sum(1), 1)
            res.setdefault(ent, []).append((s, x.mean(), *np.percentile(bs, [2.5, 97.5])))
    style = {"detfield": ("#c0392b", "-", "o", "DetField (ours)"), "harris": ("#2c7fb8", "-", "o", "Harris-3D (best $k$)"),
             "charris": ("#8e44ad", "--", "s", "Continuous Harris-3D (best $k$)"),
             "iss": ("#e69f00", "-", "o", "ISS (best radius)"), "random": ("#7f7f7f", "-", "o", "Random")}
    plt.rcParams.update({"font.family": ["DejaVu Sans"], "mathtext.fontset": "dejavusans"})
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for ent in ("detfield", "harris", "charris", "iss", "random"):
        r = np.array(res[ent])
        c, ls, mk, lab = style[ent]
        print(f"{lab:32s} " + "  ".join(f"{x:g}: {m:.1f} [{lo:.1f},{hi:.1f}]" for x, m, lo, hi in r))
        ax.fill_between(r[:, 0], r[:, 2], r[:, 3], color=c, alpha=0.12, lw=0)
        ax.plot(r[:, 0], r[:, 1], ls, color=c, lw=0.6, marker=mk, ms=2.2, mec=c, mew=0, label=lab,
                zorder=3 if ent == "detfield" else 2)
    xs = sorted(res["detfield"][i][0] for i in range(len(res["detfield"])))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.set_xlabel("Point spacing $h$ (normalized coordinates)", size=9)
    ax.set_ylabel("Localization success (%)", size=9)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#e4e4e0", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(0, 47)
    ax.set_xlim(xs[0] - (xs[-1] - xs[0]) * 0.04, xs[-1] + (xs[-1] - xs[0]) * 0.04)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", handlelength=2.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)
    print("saved", out)


def scenes(dirs):
    d = pd.concat([pd.read_csv(f) for x in dirs for f in sorted(Path(x).glob("*.csv"))])
    d = d.drop_duplicates(["crop", "K", "ref", "qry", "method"])
    d["mm"] = d.method.str.extract(r"_s(\d+)$")[0].astype(int)
    d["arm"] = d.method.str.replace(r"_s\d+$", "", regex=True)
    for name, (R, t) in (("5 deg, 10 cm", (5, 0.10)), ("5 deg, 5 cm", (5, 0.05))):
        d["y"] = 100.0 * ((d.e_R.fillna(999) < R) & (d.e_t.fillna(999) < t))
        crops = sorted(d.crop.unique())
        idx = np.random.default_rng(0).integers(0, len(crops), (20000, len(crops)))
        print(f"## {name}, {len(crops)} crops")
        for mm, g in sorted(d.groupby("mm")):
            piv = g.pivot_table(index=["crop", "K", "ref", "qry"], columns="arm", values="y")
            ours = [a for a in piv.columns if a.startswith("detfield")][0]
            line = f"  h = {mm} mm: DetField {piv[ours].mean():.1f}"
            for b in [a for a in piv.columns if a.startswith(("harris", "charris"))]:
                line += f" | {b} {piv[b].mean():.1f}, DetField - {b} " + "{:+.2f} [{:+.2f},{:+.2f}]".format(
                    *boot(piv, ours, b, crops, idx, 0))
            print(line)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "objects_test":
        objects_test(sys.argv[2], [f for p in sys.argv[3:] for f in glob.glob(p)])
    elif what == "objects_figure":
        objects_figure(sys.argv[2], [f for p in sys.argv[3:] for f in glob.glob(p)])
    elif what == "scenes":
        scenes(sys.argv[2:])
