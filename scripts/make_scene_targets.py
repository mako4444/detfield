"""Training targets of the real-scene crops (Section 3.4.3 and the ablation of Section 3.11).

Input: sal_rendered.npy (the rendered target, provided with the crops) and the
photographic bake of scripts/bake_photo_target.py. Output:
  sal_target.npy    the photographic target: points observed in the photographs take the
                    rank of sal_rgb among them, the other points the rank of the rendered
                    target among them; the result is mapped to the value distribution of
                    the rendered target. Crops without photographs keep the rendered ranks.
  sal_prior.npy     the same with half of the rank taken from Harris-3D (ablation only;
                    needs harris_feat.npy from scripts/bake_features.py --harris)
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def combine(s, r, h, w):
    combo = w * r if h is None else w * r + (1 - w) * rankdata(h) / len(h)
    order = rankdata(combo, method="ordinal").astype(np.int64) - 1
    return np.sort(s)[order].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops_root", required=True)
    ap.add_argument("--lists", required=True, nargs="+")
    ap.add_argument("--photo_root", required=True, help="output of scripts/bake_photo_target.py")
    ap.add_argument("--prior", action="store_true", help="also write sal_prior.npy")
    a = ap.parse_args()
    for f in a.lists:
        for v, c in [l.split() for l in open(f) if l.strip()]:
            D = Path(a.crops_root) / v / c
            s = np.load(D / "sal_rendered.npy").astype(np.float64)
            r = np.empty(len(s))
            g = Path(a.photo_root) / v / c
            if (g / "sal_rgb.npy").exists():
                rgb = np.load(g / "sal_rgb.npy").astype(np.float64)
                m = np.load(g / "cnt_rgb.npy") > 0
                r[m] = rankdata(rgb[m]) / max(m.sum(), 1)
                r[~m] = rankdata(s[~m]) / max((~m).sum(), 1)
            else:
                r = rankdata(s) / len(s)
            np.save(D / "sal_target.npy", combine(s, r, None, 1.0))
            if a.prior:
                np.save(D / "sal_prior.npy", combine(s, r, np.load(D / "harris_feat.npy").astype(np.float64), 0.5))
            print(f"{v}/{c}", flush=True)


if __name__ == "__main__":
    main()
