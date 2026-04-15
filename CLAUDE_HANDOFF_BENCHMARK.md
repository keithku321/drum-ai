# Claude Handoff: Python 3 Benchmark Resume

## Current status

- The in-progress benchmark run has been stopped.
- Partial benchmark results were synced back to the host at:
  - `C:\Users\User\Downloads\掉比AI\benchmark_dataset\benchmark_results\py3_rule_partial`
- Current partial counts on host:
  - `predictions`: 20
  - `reports`: 20
  - `stems`: 21
  - `plots`: 0

## Code changes already integrated

- `backend/app/pipeline/separator.py`
  - Removed invalid Demucs CLI flag `--wav`
  - Added FFmpeg pre-conversion so non-WAV inputs are converted to WAV before Demucs
- `backend/app/benchmark_suite.py`
  - Ensures `plots/` directory is created before saving the aggregate confusion matrix
- `backend/requirements.txt`
  - Added `nvidia-npp>=13.1.0.44`
- `backend/Dockerfile`
  - Added `LD_LIBRARY_PATH` entries for NVIDIA runtime libs used by the installed PyTorch stack

## Important runtime note

The host Python 3 environment does not have `torch`, so the successful path used container Python 3 inside `drum-ai-api-1`.

The benchmark was run in the container with:

```sh
cd /backend
export LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cu13/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/site-packages/nvidia/nccl/lib:/usr/local/lib/python3.11/site-packages/nvidia/nvshmem/lib:/usr/local/lib/python3.11/site-packages/nvidia/cusparselt/lib:$LD_LIBRARY_PATH
PYTHONUNBUFFERED=1 python3 -u -m app.benchmark_suite /tmp/benchmark_dataset --backend rule --group-hihats --output-dir /tmp/benchmark_dataset/benchmark_results/py3_rule --overwrite-predictions
```

## Recommended continuation

1. Rebuild or update the running container so it includes:
   - the repo changes above
   - `nvidia-npp`
2. Reuse the synced partial results instead of starting from zero.
3. Resume the remaining songs and write the finished output to:
   - `C:\Users\User\Downloads\掉比AI\benchmark_dataset\benchmark_results\py3_rule`
4. Generate:
   - `summary.json`
   - `plots/aggregate_confusion_matrix.png`

## Partial result source

- Host partial results:
  - `C:\Users\User\Downloads\掉比AI\benchmark_dataset\benchmark_results\py3_rule_partial`

## Validation target

When complete, verify that:

- `predictions` count is 30
- `reports` count is 30
- `summary.json` exists
- `plots/aggregate_confusion_matrix.png` exists
