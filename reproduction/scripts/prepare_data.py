"""Build the standardised TEST split that the official meta_mvtec.json / meta_visa.json refer to.

Same file names, order and mask binarisation as the authors' dataset/make_dataset.py. Differences: only the test split is written
(testing never reads the training images), and MVTec AD images are symlinks to the lossless original PNGs instead of BMP copies.
VisA JPGs are decoded with OpenCV and stored as BMP, as the authors do.
usage: python reproduction/scripts/prepare_data.py --code code --mvtec <MVTec AD root> --visa <VisA root> --out data
"""
import argparse, glob, json, os, shutil
from concurrent.futures import ThreadPoolExecutor
import cv2, pandas as pd

ap = argparse.ArgumentParser()
for k in ("code", "mvtec", "visa", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
cv2.setNumThreads(1)
MV = ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper']
VI = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
jobs = []  # (kind, source, destination)

def mvtec():
    i = 0
    for c in MV:
        i += len(glob.glob(os.path.join(a.mvtec, c, "train", "good", "*.png")))
        for d in sorted(os.listdir(os.path.join(a.mvtec, c, "test"))):
            for f in sorted(glob.glob(os.path.join(a.mvtec, c, "test", d, "*.png"))):
                n = f"mvtec_{d}_{i:06d}"
                jobs.append(("link", f, f"mvtec/{c}/test/{'good' if d == 'good' else 'anomaly'}/{n}.bmp"))
                if d != "good":
                    m = os.path.join(a.mvtec, c, "ground_truth", d, os.path.basename(f).replace(".png", "_mask.png"))
                    jobs.append(("mask128", m, f"mvtec/{c}/ground_truth/anomaly/{n}.png"))
                i += 1

def visa():
    i, csv = 0, pd.read_csv(os.path.join(a.visa, "split_csv", "1cls.csv"))
    for c in VI:
        for phase in ("train", "test"):
            for r in csv[(csv["object"] == c) & (csv["split"] == phase)].itertuples():
                if phase == "test":
                    bad = r.label == "anomaly"
                    n = f"visa_{os.path.basename(r.image).split('.')[0]}_{i:06d}"
                    jobs.append(("img", os.path.join(a.visa, r.image), f"visa/{c}/test/{'anomaly' if bad else 'good'}/{n}.bmp"))
                    if bad:
                        jobs.append(("mask0", os.path.join(a.visa, r.mask), f"visa/{c}/ground_truth/anomaly/{n}.png"))
                i += 1

def do(j):
    kind, src, dst = j; dst = os.path.join(a.out, dst)
    if os.path.lexists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if kind == "link":
        os.symlink(os.path.abspath(src), dst); return
    im = cv2.imread(src, cv2.IMREAD_COLOR if kind == "img" else cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise RuntimeError("cannot read " + src)
    if kind != "img":
        im = (im > (128 if kind == "mask128" else 0)).astype("uint8") * 255
    tmp = dst[:-4] + ".part" + dst[-4:]
    cv2.imwrite(tmp, im); os.replace(tmp, dst)

mvtec(); visa()
with ThreadPoolExecutor(6) as ex:
    list(ex.map(do, jobs))
for ds in ("mvtec", "visa"):
    src = os.path.join(a.code, "dataset", "mvisa", "data", f"meta_{ds}.json")
    shutil.copy(src, a.out)
    items = [x for v in json.load(open(src))["test"].values() for x in v]
    miss = [p for x in items for p in (x["img_path"], x["mask_path"]) if p and not os.path.exists(os.path.join(a.out, p))]
    print(f"{ds}: {len(items)} test images in the official meta file, {len(miss)} files missing", miss[:3])
    if miss:
        raise SystemExit("the prepared data do not match the official meta file")
