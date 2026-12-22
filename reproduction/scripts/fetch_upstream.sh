#!/usr/bin/env bash
# Download the official Bayes-PFL code at the exact commit used, and the authors' released weights from the Google Drive links of their README.
# usage: bash reproduction/scripts/fetch_upstream.sh [dest]
set -euo pipefail
DEST=${1:-code}
HERE=$(cd "$(dirname "$0")/.." && pwd)
COMMIT=8f155a07e734913e021c33c469f16a1f75c60e5d
[ -d "$DEST/.git" ] || git clone https://github.com/xiaozhen228/Bayes-PFL.git "$DEST"
git -C "$DEST" checkout --quiet "$COMMIT"
mkdir -p "$DEST/bayes_weight" "$DEST/pretrained_weight"
get(){ [ -s "$2" ] || curl -L --fail -o "$2" "$1"; }
drive(){ get "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t" "$2"; }
drive 1rNs_rdTmrg4JshmKHotq6AN1gqTpPjvm "$DEST/bayes_weight/train_visa.pth"
drive 1EHa4jPi7r8jmRVURoZ4yH2-jqDt6K1Ni "$DEST/bayes_weight/train_mvtec.pth"
get https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt "$DEST/pretrained_weight/ViT-L-14-336px.pt"
(cd "$DEST" && sha256sum -c "$HERE/provenance/checkpoints.sha256")
