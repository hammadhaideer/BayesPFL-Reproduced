# Bayes-PFL (CVPR 2025) - reproduction report

Independent reproduction. Paper: Qu, Tao, Gong, Qu, Chen, Zhang, Wang, Ding, *Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection*, CVPR 2025, pp. 30398-30408 ([proceedings page](https://openaccess.thecvf.com/content/CVPR2025/html/Qu_Bayesian_Prompt_Flow_Learning_for_Zero-Shot_Anomaly_Detection_CVPR_2025_paper.html)). Official code: [xiaozhen228/Bayes-PFL](https://github.com/xiaozhen228/Bayes-PFL), commit `8f155a07e734913e021c33c469f16a1f75c60e5d`. Its README states the MIT licence but the repository has no licence file, so nothing of it is stored here (see `scripts/fetch_upstream.sh`).

## What was run
The authors' unmodified `test.py` with the arguments of their `test.sh`: MVTec AD with the VisA-trained weights and VisA with the MVTec-trained weights. Five seeds: 333 (the authors' default) and 1 to 4; the seed controls the Monte Carlo sampling of the prompts. Nothing was re-trained; the authors' released weights were evaluated (SHA-256 in `provenance/checkpoints.sha256`). 10 runs; commands in `results/commands.tsv`, per-category tables in `results/logs/<dataset>/seed<k>/log.txt`, parsed values in `results/metrics.json`. MVTec AD seed 1 appears twice in the commands: the first attempt stopped before its results were written (deviation 4) and was repeated.

## Results (paper Table 1, column Bayes-PFL; all values in %)
The table is in the README and in [tables/summary.csv](tables/summary.csv). All 12 means are within 0.62 points of the paper; image AUROC is within 0.17.

![](../figures/results.png)

## Gaps
The paper reports the average of five seeds without a standard deviation. Several differences are small but larger than my spread over seeds: PRO (+0.48 MVTec AD, +0.62 VisA), image AP on MVTec AD (-0.53), pixel AP (-0.55) and pixel AUROC (+0.33) on VisA. Sampling noise at test time therefore does not explain them. Two possible reasons, **neither tested here**:
- the released weights are one trained model per dataset, while the paper's five seeds may include re-training;
- PRO is not computed by the released code (deviation 1), so the paper's exact PRO settings are not known.

## Deviations from the paper's setup (all listed)
1. **PRO.** In the released metric function the PRO call is commented out and `aupro_px = 0` is printed. `run_bayespfl.py` computes PRO on the same smoothed maps with the definition of the authors' own `cal_pro_score` (200 thresholds, FPR < 0.3). `tests/test_fast_pro.py` checks that the faster implementation equals theirs to 1e-9 ([log](../logs/test_fast_pro.log)).
2. **Unused training packages.** `imgaug` and `albumentations` are replaced by inert stubs if not installed. `datasets.py` creates augmentation objects in its constructor, but test mode does not apply them.
3. **Visualisations skipped.** The per-image overlay files are not written.
4. **Output path.** The authors write their CSV to `./` + `save_path`, which fails for an absolute path; the launcher passes a relative one. Runs that were already going when this was found used a link that made the same path valid. The metrics are not affected.
5. **Data preparation.** `scripts/prepare_data.py` builds only the test split that the official meta files list (1725 MVTec AD and 2162 VisA images), with the authors' file names and mask rules. MVTec AD images are links to the original PNGs instead of BMP copies.
6. **Environment.** torch 2.5.1, NumPy 2.4.4, pandas 3.0.3 on an NVIDIA A40 (`provenance/pip_freeze.txt`), not the authors' versions or their RTX 3090.
7. **Not reproduced:** the other five industrial datasets and the medical datasets of Table 1, the ablations and training.

Nothing was tuned, and no test label was used to choose a setting.

## What I learned
- The Monte Carlo sampling adds little noise to dataset means: the standard deviation over five seeds is at most 0.24 for image AUROC and 0.08 for PRO.
- Single categories move more: MVTec AD `toothbrush` pixel AP ranges from 34.0 to 38.6 and its image AUROC from 88.9 to 92.2.

## Limitations I observed
- **The image score depends on the whole test set.** `calcuate_metric_pixel` min-max normalises both score terms over all test images of a category before adding them. A single image has no score of its own, and adding or removing images can change the ranking of the others.
- **Category-specific setting.** The number of top pixels in the image score is chosen by category name: 20 for `capsules`, `macaroni1`, `macaroni2`, `pipe_fryum`, `screw`, `cashew` and `chewinggum`, 2000 for all others. For a new product this choice is open.
- **Weak categories.** Mean image AUROC is 68.1 on VisA `macaroni2` (pixel AP 1.7) and 76.0 on MVTec AD `metal_nut`; mean PRO on MVTec AD `transistor` is 55.4.
