# BayesPFL-Reproduced: Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection

**Reproduction** of the paper [Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2025/html/Qu_Bayesian_Prompt_Flow_Learning_for_Zero-Shot_Anomaly_Detection_CVPR_2025_paper.html) (Bayes-PFL, CVPR 2025, pp. 30398-30408). This is **not** the official implementation. Official code: [xiaozhen228/Bayes-PFL](https://github.com/xiaozhen228/Bayes-PFL) (its README states the MIT licence; the repository has no separate licence file).

The authors' code and weights are not copied here: [reproduction/scripts/fetch_upstream.sh](reproduction/scripts/fetch_upstream.sh) downloads them from the official sources at the exact commit used (`8f155a07e734913e021c33c469f16a1f75c60e5d`) and checks their SHA-256.

## Introduction
Bayes-PFL models the text-prompt space of a frozen CLIP ViT-L/14@336px as a probability distribution. Normalising flows learn an image-specific and an image-agnostic distribution; prompts are sampled from them (Monte Carlo) and ensembled, and a residual cross-attention module aligns the text embeddings with patch features. Weights trained on one industrial dataset are applied to other datasets without further training.

In this reproduction only the evaluation protocol is re-run: the authors' released weights are evaluated, nothing is re-trained. Status: **reproduced** (all 12 values within 0.62 points of the paper, image AUROC within 0.17).

![](figures/results.png)

## Reproduction results (paper vs reproduced)
| Dataset | Metric | Shots | Paper | Reproduced (mean ± std over seeds) | Diff |
|---|---|---|---|---|---|
| MVTec AD | I-AUROC | 0 | 92.3 | 92.28 ± 0.15 | -0.02 |
| MVTec AD | I-F1max | 0 | 93.1 | 92.92 ± 0.15 | -0.18 |
| MVTec AD | I-AP | 0 | 96.7 | 96.17 ± 0.14 | -0.53 |
| MVTec AD | P-AUROC | 0 | 91.8 | 91.90 ± 0.01 | +0.10 |
| MVTec AD | PRO | 0 | 87.4 | 87.88 ± 0.08 | +0.48 |
| MVTec AD | P-AP | 0 | 48.3 | 48.49 ± 0.20 | +0.19 |
| VisA | I-AUROC | 0 | 87.0 | 87.17 ± 0.24 | +0.17 |
| VisA | I-F1max | 0 | 84.1 | 83.85 ± 0.33 | -0.25 |
| VisA | I-AP | 0 | 89.2 | 89.52 ± 0.23 | +0.32 |
| VisA | P-AUROC | 0 | 95.6 | 95.93 ± 0.04 | +0.33 |
| VisA | PRO | 0 | 88.9 | 89.52 ± 0.07 | +0.62 |
| VisA | P-AP | 0 | 29.8 | 29.25 ± 0.18 | -0.55 |

Paper: Table 1, average of five seeds (no std given). Reproduced: seeds 333 and 1 to 4. All values in %. PRO is not computed by the released code; it is computed here with the authors' own definition. Run records, gaps and every deviation are in [reproduction/REPRODUCTION.md](reproduction/REPRODUCTION.md).

## Running Bayes-PFL (reproduced)

### Environment Installation
```
git clone https://github.com/hammadhaideer/BayesPFL-Reproduced.git
cd BayesPFL-Reproduced
pip install -r reproduction/requirements.txt
```

### Prepare pretrained checkpoints
```
bash reproduction/scripts/fetch_upstream.sh code
```
fetches the official code, the authors' `train_visa.pth` and `train_mvtec.pth`, and OpenAI's CLIP `ViT-L-14-336px.pt`.

### Prepare data
Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and [VisA](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar) (original layout with `split_csv/1cls.csv`), then
```
python reproduction/scripts/prepare_data.py --code code --mvtec /path/MVTec-AD --visa /path/VisA --out data
```

#### Data format
```
data
├── mvtec
    ├── bottle
        ├── test
        ├── ground_truth
    ├── ...
├── visa
    ├── candle
        ├── test
        ├── ground_truth
    ├── ...
├── meta_mvtec.json
├── meta_visa.json
```

### Run the test script
```
bash test.sh
```
runs MVTec AD and VisA with five seeds (`SMOKE=1 bash test.sh` = one run). Afterwards
```
python reproduction/scripts/parse_logs.py
python reproduction/scripts/make_figure.py
```
write `reproduction/tables/summary.csv` and `figures/results.png`.

## Common evaluation interface
`eval_protocol.py` scores one folder of images with the frozen official weights. The interface is the same in every `*-Reproduced` repository.
```
python eval_protocol.py --ref_dir REF --query_dir QUERY --out_dir OUT --category bottle --shots 1 --seed 333 --device cuda:0 --img_size 518 --weights visa
```
```
OUT
├── scores.csv        # filename,image_score (higher = more anomalous)
├── maps
    ├── <stem>.npy    # float16 anomaly map, 518x518
├── run_info.json     # official commit, checkpoint SHA-256, settings, versions, time
```
- Zero-shot method: `--ref_dir` and `--shots` are accepted and ignored.
- `--weights visa` = trained on VisA (use it for MVTec AD), `--weights mvtec` = trained on MVTec AD (use it for every other dataset).
- The official image score is min-max normalised over all images of a category. `eval_protocol.py` does the same over the query folder, so scores of two different calls are not comparable, and a score can change when other images are added to the folder.
- Prompts are sampled at random; `--seed` fixes them.

Test it (smoke and determinism test, log: [logs/smoke_test.log](logs/smoke_test.log)):
```
python tests/smoke_test.py --mvtec /path/MVTec-AD --device cuda:0
```

## Citation:
If you found Bayes-PFL useful, please cite the original paper (this repository only reproduces it):
```
@InProceedings{Qu_2025_CVPR,
    author    = {Qu, Zhen and Tao, Xian and Gong, Xinyi and Qu, ShiChen and Chen, Qiyu and Zhang, Zhengtao and Wang, Xingang and Ding, Guiguang},
    title     = {Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {30398-30408}
}
```

## Acknowledgement
All credit for the method, code and weights goes to the authors of Bayes-PFL ([xiaozhen228/Bayes-PFL](https://github.com/xiaozhen228/Bayes-PFL)). The README structure follows [UniVAD](https://github.com/FantasticGNU/UniVAD).
