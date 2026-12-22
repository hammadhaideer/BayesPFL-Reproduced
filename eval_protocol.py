"""Common evaluation entry point of the *-Reproduced repositories (Bayes-PFL, CVPR 2025).

Runs the frozen official Bayes-PFL inference (forward pass of the authors' test.py, score fusion of their calcuate_metric_pixel) on a folder of query images:
  out_dir/scores.csv        filename,image_score       (higher = more anomalous)
  out_dir/maps/<stem>.npy   float16 anomaly map        (higher = more anomalous; the caller resizes it)
  out_dir/run_info.json     method, official repo + commit, checkpoint SHA-256, image size, shots, seed, versions, wall-clock time

Zero-shot method: --ref_dir and --shots are accepted and IGNORED.
--category is the class name given to the authors' prompt module. It also selects the number of top pixels in the image score, which the
authors' code sets by name (20 for capsules, macaroni1, macaroni2, pipe_fryum, screw, cashew, chewinggum; 2000 for every other name).
The official image score min-max normalises its two terms over all images of the category, so scores are relative to the query folder:
do not compare scores of different calls. Prompts are sampled at random (Monte Carlo), fixed by --seed and the sorted file order.
Frozen released weights only; no tuning; labels and masks are never read.

example:
  python eval_protocol.py --query_dir Q --out_dir out --ref_dir R --category screw --shots 1 --seed 333 --device cuda:0 --img_size 518 --weights visa
"""
import argparse, csv, hashlib, json, os, random, subprocess, sys, time
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("--ref_dir", default=None, help="ignored (zero-shot method)")
ap.add_argument("--query_dir", required=True); ap.add_argument("--out_dir", required=True)
ap.add_argument("--category", required=True); ap.add_argument("--shots", type=int, default=0, help="ignored (zero-shot method)")
ap.add_argument("--seed", type=int, default=333); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--img_size", type=int, default=518, help="native size of the method")
ap.add_argument("--weights", choices=["mvtec", "visa"], default="mvtec", help="released weights trained on this dataset; pick the one NOT trained on the data you evaluate")
ap.add_argument("--code", default=os.environ.get("BAYESPFL_CODE", "code"), help="official code (reproduction/scripts/fetch_upstream.sh)")
a = ap.parse_args()
t0 = time.time()
code, query_dir, out_dir = (os.path.abspath(p) for p in (a.code, a.query_dir, a.out_dir))
exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
names = sorted(f for f in os.listdir(query_dir) if f.lower().endswith(exts))
if not names:
    sys.exit(f"no images in {query_dir}")
if len({os.path.splitext(n)[0] for n in names}) != len(names):
    sys.exit("two query images share the same file stem; map files would overwrite each other")
os.chdir(code); sys.path.insert(0, code)

import numpy as np, torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor
from models.VPB import Context_Prompting, TextEncoder
from models.model_CLIP import Load_CLIP, tokenize

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def commit():
    try: return subprocess.check_output(["git", "-C", code, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return "unknown"

if a.device.startswith("cuda"):
    torch.cuda.set_device(torch.device(a.device))
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
device = torch.device(a.device)
ckpt, clip_path = os.path.join("bayes_weight", f"train_{a.weights}.pth"), os.path.join("pretrained_weight", "ViT-L-14-336px.pt")
cfg = json.load(open("open_clip_local/model_configs/ViT-L-14-336.json"))
args = SimpleNamespace(model="ViT-L-14-336", image_size=a.img_size, pretrained="openai", features_list=[6, 12, 18, 24], num_flows=10, prompt_context_len=5,
                       prompt_num=3, prompt_state_len=5, sample_num=10, device_id=device.index or 0, seed=a.seed, dataset="custom",
                       vision_width=cfg["vision_cfg"]["width"], text_width=cfg["text_cfg"]["width"], embed_dim=cfg["embed_dim"])  # authors' test.sh
clip_model, _, _ = Load_CLIP(a.img_size, clip_path, device=device)
clip_model.to(device).eval()
text_encoder = TextEncoder(clip_model, args)
model = Context_Prompting(args=args).to(device).eval()
model.load_state_dict(torch.load(ckpt, map_location=device)["MyModel"], strict=True)
tf = Compose([Resize((a.img_size, a.img_size), interpolation=InterpolationMode.BICUBIC), CenterCrop((a.img_size, a.img_size)), lambda im: im.convert("RGB"), ToTensor(),
              Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])

top_k = 20 if a.category in ("capsules", "macaroni1", "macaroni2", "pipe_fryum", "screw", "cashew", "chewinggum") else 2000
R = args.prompt_num * args.sample_num
os.makedirs(os.path.join(out_dir, "maps"), exist_ok=True)
text_scores, map_scores = [], []
with torch.no_grad():
    for n in names:
        x = tf(Image.open(os.path.join(query_dir, n))).unsqueeze(0).to(device)
        feat, _, patches = clip_model.encode_image(x, args.features_list)
        text, _ = model.forward_ensemble(text_encoder, feat, patches, [a.category], device, tokenize, mode="test")
        pro_img, maps = model(text, feat, patches, stage=2, mode="test")
        pro_img = pro_img.squeeze(2)
        text_scores.append(float(torch.stack([torch.stack([pro_img[0, i], pro_img[0, i + R]]).softmax(-1)[1] for i in range(R)]).mean()))
        amap = np.mean([torch.softmax(torch.stack([m[:, i], m[:, i + R]], dim=1), dim=1)[0, 1].cpu().numpy() for m in maps for i in range(R)], axis=0)
        k = min(top_k, amap.size)
        map_scores.append(float(np.partition(amap.ravel(), -k)[-k:].mean()))
        np.save(os.path.join(out_dir, "maps", os.path.splitext(n)[0] + ".npy"), gaussian_filter(amap, sigma=8).astype(np.float16))
norm = lambda v: (np.array(v) - min(v)) / (max(v) - min(v) + 1e-8)
scores = 0.5 * norm(text_scores) + 0.5 * norm(map_scores)
with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["filename", "image_score"]); w.writerows((n, float(s)) for n, s in zip(names, scores))
json.dump({"method": "Bayes-PFL (CVPR 2025)", "official_repo": "https://github.com/xiaozhen228/Bayes-PFL", "official_commit": commit(),
           "checkpoints": {os.path.basename(p): sha(p) for p in (ckpt, clip_path)}, "category": a.category, "top_k_pixels": top_k, "img_size": a.img_size,
           "shots": a.shots, "shots_used": 0, "seed": a.seed, "n_queries": len(names), "device": a.device, "torch": torch.__version__, "cuda": torch.version.cuda,
           "pixel_maps": True, "score_normalised_over_query_folder": True, "wall_clock_seconds": round(time.time() - t0, 1)},
          open(os.path.join(out_dir, "run_info.json"), "w"), indent=1)
print(f"wrote {len(names)} scores and maps to {out_dir}")
