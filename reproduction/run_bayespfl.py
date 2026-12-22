"""Thin launcher around the authors' unmodified test.py (Bayes-PFL). Everything here is outside the authors' files:

1. imgaug / albumentations are replaced by inert stubs when they are not installed: datasets.py builds augmenters in its constructor,
   but test mode never applies them.
2. The per-image visualisations written by the metric function are skipped (disk I/O only).
3. The released metric function has the PRO call commented out and prints aupro_px = 0. PRO is computed here on the same smoothed maps
   (gaussian, same sigma) with the definition of the authors' own cal_pro_score; fast_pro is a faster equivalent
   (reproduction/tests/test_fast_pro.py). The values are appended to the authors' log as 'PRO <category>: x' / 'PRO mean: x'.
4. --save_path is made relative to the code directory: the authors write their CSV to './' + save_path, which fails for absolute paths.

usage: python reproduction/run_bayespfl.py --code code -- <arguments of test.py>
"""
import argparse, importlib.util, os, runpy, sys
from unittest.mock import MagicMock
import numpy as np


def fast_pro(masks, amaps, max_step=200, expect_fpr=0.3):
    """cal_pro_score of models/metric_and_visualization.py with every region extracted once and thresholds counted by binary search."""
    from skimage import measure
    from sklearn.metrics import auc
    lo, hi = amaps.min(), amaps.max()
    ths = np.arange(lo, hi, (hi - lo) / max_step)
    regions = [np.sort(m[r.coords[:, 0], r.coords[:, 1]]) for m, g in zip(amaps, masks) for r in measure.regionprops(measure.label(g))]
    normal = np.sort(amaps[masks == 0].ravel())
    above = lambda s: 1.0 - np.searchsorted(s, ths, side="right") / s.size
    pros, fprs = np.mean([above(s) for s in regions], axis=0), above(normal)
    keep = fprs < expect_fpr
    f = fprs[keep]
    return auc((f - f.min()) / (f.max() - f.min()), pros[keep])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    code = os.path.abspath(a.code)
    os.chdir(code); sys.path.insert(0, code)
    for name in ("imgaug", "albumentations"):
        if importlib.util.find_spec(name) is None:
            sys.modules[name] = MagicMock()
            if name == "imgaug":
                sys.modules["imgaug.augmenters"] = MagicMock()
    import models.metric_and_visualization as M
    M.visualization = lambda *x, **k: None
    official = M.calcuate_metric_pixel

    def with_pro(results, obj_list, logger, alpha=0.9, sigm=4, args=None):
        official(results, obj_list, logger, alpha=alpha, sigm=sigm, args=args)
        vals = []
        for obj in obj_list:
            idx = [i for i, c in enumerate(results["cls_names"]) if c == obj]
            gt = np.array([results["imgs_masks"][i].cpu().numpy() for i in idx]).squeeze().astype(int)
            pr = np.array([results["anomaly_maps"][i] for i in idx])
            if sigm:
                pr = M.gaussian_filter(pr, sigma=sigm, axes=(1, 2))
            vals.append(100 * fast_pro(gt, pr.squeeze()))
            logger.info("PRO %s: %.4f", obj, vals[-1])
        logger.info("PRO mean: %.4f", np.mean(vals))
    M.calcuate_metric_pixel = with_pro
    rest = [x for x in a.rest if x != "--"]
    if "--save_path" in rest:
        i = rest.index("--save_path") + 1
        rest[i] = os.path.relpath(rest[i], code)
    sys.argv = ["test.py"] + rest
    runpy.run_path(os.path.join(code, "test.py"), run_name="__main__")


if __name__ == "__main__":
    main()
