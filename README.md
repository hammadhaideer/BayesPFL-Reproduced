# BayesPFL-Reproduced: Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection

**Reproduction** of the paper [Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2025/html/Qu_Bayesian_Prompt_Flow_Learning_for_Zero-Shot_Anomaly_Detection_CVPR_2025_paper.html) (Bayes-PFL, CVPR 2025, pp. 30398-30408). This is **not** the official implementation. Official code: [xiaozhen228/Bayes-PFL](https://github.com/xiaozhen228/Bayes-PFL) (its README states the MIT licence; the repository has no separate licence file).

The authors' code and weights are not copied here: [reproduction/scripts/fetch_upstream.sh](reproduction/scripts/fetch_upstream.sh) downloads them from the official sources at the exact commit used (`8f155a07e734913e021c33c469f16a1f75c60e5d`) and checks their SHA-256.

## Introduction
Bayes-PFL models the text-prompt space of a frozen CLIP ViT-L/14@336px as a probability distribution. Normalising flows learn an image-specific and an image-agnostic distribution; prompts are sampled from them (Monte Carlo) and ensembled, and a residual cross-attention module aligns the text embeddings with patch features. Weights trained on one industrial dataset are applied to other datasets without further training.

In this reproduction only the evaluation protocol is re-run: the authors' released weights are evaluated, nothing is re-trained. Status: **in progress** - results are added when the runs finish; no number is shown until it comes from a run.

## Running Bayes-PFL (reproduced)

### Environment Installation
```
git clone https://github.com/hammadhaideer/BayesPFL-Reproduced.git
cd BayesPFL-Reproduced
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
