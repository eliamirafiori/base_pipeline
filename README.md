# BASE PIPELINE

In this work I'm trying to implement the basic pipeline in order to see how different KFS methods influence the responses of a VLM.

conda activate base_pipeline

uv run src/main.py

uv run src/test_kfs.py

uv run src/test_vlm_kfs.py

### SKS + QCCR

export CACHE_ROOT="${SLURM_TMPDIR:-/tmp/$USER}"
mkdir -p "$CACHE_ROOT/hf_cache" "$CACHE_ROOT/vsi_videos" "$CACHE_ROOT/uv_cache"
export HF_HOME="$CACHE_ROOT/hf_cache"
export UV_CACHE_DIR="$CACHE_ROOT/uv_cache"
export VSI_CACHE_DIR="$CACHE_ROOT/vsi_videos"

#### Generate SKS Teacher Pseudo-Labels (build-labels)

uv run python sks_qccr.py build-labels \
  --config debiased \
  --teacher-model qwen2.5-vl-7b \
  --max-scenes 40 \
  --video-cache-dir "$CACHE_ROOT/vsi_videos" \
  --output-dir ./sks_data

#### Train the SKS + QCCR Gaussian Selector (train)

uv run python sks_qccr.py train \
  --data-dir ./sks_data \
  --save-path ./sks_qccr.pt \
  --epochs 25 \
  --num-gaussians 16

#### Inspect Explainable Temporal Evidence Windows (explain)

uv run python sks_qccr.py explain \
  --data-dir ./sks_data \
  --ckpt ./sks_qccr.pt \
  --top-k 8 \
  --num-examples 5

## ENVIRONMENT

I'm using Python 3.10, with a Virtual Environment.

In the requirements.txt file you can check the libraries used in this project.

OS: Fedora Linux 43 (Workstation Edition) x86_64
CPU: AMD Ryzen 5 3600 (12) @ 4.05 GHz
GPU: NVIDIA GeForce GTX 980 Ti
Memory: 23.40 GiB

I used this website to check for PyTorch compatibility with my GPU: [GitHub](https://racinmat.github.io/pytorch-compatibility/)

## PRELIMINARY RESULTS

### VSI-BENCH EVALUATION SUMMARY (10 VIDEOS)

Method: Fourier (Freq Domain)            | Avg Frames: 3078.3 | Overall Accuracy: 16.55%
Method: Pixel/Intensity (Smoothed SAD)   | Avg Frames: 27.0 | Overall Accuracy: 17.24%
Method: Spatial HSV Histogram            | Avg Frames: 21.0 | Overall Accuracy: 14.94%
Method: Local Descriptors (ORB)          | Avg Frames: 448.1 | Overall Accuracy: 13.79%
Method: Optical Flow (Sparse LK)         | Avg Frames: 533.3 | Overall Accuracy: 13.79%
Method: Optical Flow (Dense Farneback)   | Avg Frames: 151.0 | Overall Accuracy: 15.17%
Method: Stacked Cascade + EgoMotion      | Avg Frames: 47.6 | Overall Accuracy: 17.24%

### VSI-BENCH (DEBIASED) TWO-STAGE SUMMARY — 10 VIDEOS (CLIP Top-6 -> BLIP-VQA)

| KFS Method                     | Avg KFs | Keep % | Sharpness | ms/frame | VLM Acc |
| ------------------------------ | ------- | ------ | --------- | -------- | ------- |
| Uniform Baseline (step=30)     | 160.5   | 3.3%   | 172.0     | 0.57     | 18.34%  |
| Fourier (Freq Domain)          | 37.9    | 0.9%   | 163.8     | 3.96     | 15.43%  |
| Pixel/Intensity (Smoothed SAD) | 388.9   | 9.0%   | 160.9     | 1.02     | 15.94%  |
| Spatial HSV Histogram          | 540.8   | 12.5%  | 133.7     | 1.70     | 16.11%  |
| Local Descriptors (ORB)        | 736.0   | 16.5%  | 141.8     | 5.61     | 15.71%  |
| Optical Flow (Sparse LK)       | 573.8   | 12.8%  | 137.9     | 2.38     | 16.17%  |
| Optical Flow (Dense Farneback) | 326.7   | 7.3%   | 148.6     | 4.21     | 14.29%  |
| Stacked Cascade + EgoMotion    | 313.5   | 7.0%   | 153.7     | 4.86     | 15.09%  |

### VSI-BENCH (DEBIASED) TWO-STAGE SUMMARY — 5 VIDEOS (CLIP Top-[8, 16, 32] -> SmolVLM2-2.2B)

| KFS Method                     | Avg KFs | Keep % | Sharpness | ms/frame | Top-8 Acc | Top-16 Acc | Top-32 Acc |
| ------------------------------ | ------- | ------ | --------- | -------- | --------- | ---------- | ---------- |
| Uniform Baseline (step=30)     | 134.2   | 3.3%   | 216.4     | 0.44     | 20.81%    | 23.37%     | 20.58%     |
| Fourier (Freq Domain)          | 34.8    | 1.0%   | 192.7     | 3.06     | 17.09%    | 18.95%     | 16.40%     |
| Pixel/Intensity (Smoothed SAD) | 409.6   | 11.3%  | 199.2     | 1.30     | 21.98%    | 25.58%     | 22.67%     |
| Spatial HSV Histogram          | 480.0   | 14.0%  | 170.8     | 1.85     | 22.91%    | 22.44%     | 19.88%     |
| Local Descriptors (ORB)        | 632.6   | 17.7%  | 188.0     | 4.84     | 23.26%    | 23.14%     | 25.00%     |
| Optical Flow (Sparse LK)       | 481.6   | 13.8%  | 177.1     | 3.25     | 20.81%    | 22.21%     | 21.74%     |
| Optical Flow (Dense Farneback) | 299.8   | 8.2%   | 185.0     | 4.26     | 21.05%    | 23.26%     | 23.95%     |
| Stacked Cascade + EgoMotion    | 90.2    | 2.4%   | 205.6     | 1.97     | 22.56%    | 21.98%     | 17.91%     |

### VSI-BENCH (DEBIASED) TWO-STAGE SUMMARY — 5 VIDEOS (CLIP Top-[8, 16, 32] -> Qwen2.5-VL-7B-Instruct)

| KFS Method                     | Avg KFs | Keep % | Sharpness | ms/frame | Top-8 Acc | Top-16 Acc | Top-32 Acc |
| ------------------------------ | ------- | ------ | --------- | -------- | --------- | ---------- | ---------- |
| Uniform Baseline (step=30)     | 134.2   | 3.3%   | 216.4     | 0.44     | 32.79%    | 27.44%     | 32.09%     |
| Fourier (Freq Domain)          | 108.2   | 3.2%   | 173.0     | 3.39     | 37.91%    | 30.58%     | 31.40%     |
| Pixel/Intensity (Smoothed SAD) | 95.6    | 2.7%   | 194.0     | 0.99     | 31.28%    | 27.91%     | 27.79%     |
| Spatial HSV Histogram          | 85.2    | 2.6%   | 161.4     | 1.20     | 32.44%    | 25.47%     | 28.72%     |
| Local Descriptors (ORB)        | 259.8   | 7.5%   | 178.6     | 4.92     | 33.49%    | 30.93%     | 31.63%     |
| Optical Flow (Sparse LK)       | 825.4   | 23.6%  | 170.5     | 3.14     | 30.35%    | 33.37%     | 34.77%     |
| Optical Flow (Dense Farneback) | 92.2    | 2.5%   | 187.9     | 4.13     | 34.77%    | 30.70%     | 31.28%     |
| Stacked Cascade + EgoMotion    | 90.2    | 2.4%   | 205.6     | 1.89     | 32.09%    | 33.72%     | 34.30%     |

### VSI-BENCH (DEBIASED) TWO-STAGE SUMMARY — 5 VIDEOS | Stage2=aks -> VLM=qwen2.5-vl-7b

| KFS Method                  | Avg KFs | Keep % | Sharpness | ms/frame | Top-8 Acc | Top-16 Acc | Top-32 Acc |
| --------------------------- | ------- | ------ | --------- | -------- | --------- | ---------- | ---------- |
| Uniform Baseline (step=30)  | 134.2   | 3.3%   | 216.4     | 0.41     | 32.67%    | 31.28%     | 34.19%     |
| Stacked Cascade + EgoMotion | 90.2    | 2.4%   | 205.6     | 1.72     | 21.16%    | 28.60%     | 32.09%     |
