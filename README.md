# BASE PIPELINE

In this work I'm trying to implement the basic pipeline in order to see how different KFS methods influence the responses of a VLM.

conda activate base_pipeline

## RUN

uv run src/main.py

uv run src/test_kfs.py

uv run src/test_vlm_kfs.py

## TODOs

- [] FIX: Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`

### CACHE

export CACHE_ROOT="${SLURM_TMPDIR:-/tmp/$USER}"
mkdir -p "$CACHE_ROOT/hf_cache" "$CACHE_ROOT/vsi_videos" "$CACHE_ROOT/uv_cache"
export HF_HOME="$CACHE_ROOT/hf_cache"
export UV_CACHE_DIR="$CACHE_ROOT/uv_cache"
export VSI_CACHE_DIR="$CACHE_ROOT/vsi_videos"

### TEST KFS + TOP-K

```shell
nohup uv run python -u src/test_kfs_topk.py > results/test_topk_$(date +%Y%m%d).log 2>&1 &
```

### TEST KFS + JEV

```shell
nohup uv run python -u src/test_kfs_jev.py > results/test_jev_$(date +%Y%m%d).log 2>&1 &
```

```shell
uv run python src/test_vlm_kfs.py \
  --config debiased \
  --vlm-model qwen2.5-vl-7b \
  --stage2-selector clip_topk \
  --max-videos 5 \
  --top-k 8 16 32
```

### TESTS

nohup uv run python -u src/test_kfs_jev.py --dataset vsi --save-json results/jev_vsi.json > results/test_jev_vsi.log 2>&1 &

nohup uv run python -u src/test_kfs_topk.py --dataset openeqa --openeqa-json data/open-eqa-v0.json --openeqa-frames data/frames > results/test_topk_openeqa.log 2>&1 &

nohup uv run python -u src/test_kfs_topk.py --dataset ego4d_nlq --ego4d-json data/nlq_val_v2.json --ego4d-clips data/ego4d_clips > results/test_topk_ego4d.log 2>&1 &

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

## KFS + TOP-K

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

### VSI-BENCH (DEBIASED) TWO-STAGE SUMMARY — 274 VIDEOS (CLIP Top-[8, 16, 32] -> Qwen/Qwen3-VL-4B-Instruct)

| KFS Method                     | Avg KFs | Keep % | Sharpness | ms/frame | Top-8 Acc | Top-16 Acc | Top-32 Acc |
| ------------------------------ | ------- | ------ | --------- | -------- | --------- | ---------- | ---------- |
| Uniform Baseline (step=30)     | 93.2    | 3.4%   | 165.4     | 0.34     | 43.53%    | 47.30%     | 51.35%     |
| Fourier (Freq Domain)          | 58.8    | 2.2%   | 150.5     | 3.23     | 42.86%    | 47.17%     | 49.14%     |
| Pixel/Intensity (Smoothed SAD) | 29.2    | 1.1%   | 170.0     | 0.89     | 40.97%    | 42.77%     | 44.83%     |
| Spatial HSV Histogram          | 46.0    | 1.7%   | 136.8     | 1.11     | 43.73%    | 47.21%     | 49.30%     |
| Local Descriptors (ORB)        | 126.0   | 5.1%   | 130.8     | 3.82     | 42.54%    | 47.36%     | 50.62%     |
| Optical Flow (Sparse LK)       | 199.8   | 7.6%   | 130.6     | 2.35     | 43.02%    | 47.03%     | 50.95%     |
| Optical Flow (Dense Farneback) | 48.9    | 1.8%   | 151.5     | 4.08     | 44.42%    | 49.59%     | 52.35%     |
| Stacked Cascade + EgoMotion    | 52.2    | 1.9%   | 167.4     | 1.30     | 44.87%    | 48.23%     | 51.66%     |

## KFS + JEV

### VSI-BENCH (DEBIASED) TWO-STAGE SUMMARY — 5 VIDEOS (PER-FRAME YES/NO Top-[8, 16, 32] -> Qwen/Qwen3-VL-4B-Instruct)

| KFS Method                     | Avg KFs | Keep % | Sharpness | ms/frame | Top-8 Acc | Top-16 Acc | Top-32 Acc |
| ------------------------------ | ------- | ------ | --------- | -------- | --------- | ---------- | ---------- |
| Uniform Baseline (step=30)     | 134.2   | 3.3%   | 216.4     | 0.36     | 46.51%    | 58.02%     | 66.16%     |
| Fourier (Freq Domain)          | 108.2   | 3.2%   | 173.0     | 3.20     | 55.12%    | 61.05%     | 65.12%     |
| Pixel/Intensity (Smoothed SAD) | 95.6    | 2.7%   | 194.0     | 0.96     | 55.23%    | 58.60%     | 59.19%     |
| Spatial HSV Histogram          | 85.2    | 2.6%   | 161.4     | 1.14     | 48.95%    | 46.16%     | 58.72%     |
| Local Descriptors (ORB)        | 176.2   | 5.2%   | 173.8     | 3.84     | 50.58%    | 58.02%     | 61.86%     |
| Optical Flow (Sparse LK)       | 356.2   | 10.3%  | 174.0     | 2.15     | 49.65%    | 54.42%     | 60.58%     |
| Optical Flow (Dense Farneback) | 92.2    | 2.5%   | 187.9     | 4.21     | 51.98%    | 60.70%     | 65.47%     |
| Stacked Cascade + EgoMotion    | 90.2    | 2.4%   | 205.6     | 1.68     | 50.12%    | 60.93%     | 66.16%     |
