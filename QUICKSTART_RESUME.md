# Drum AI Benchmark – Quick Resume

## Prerequisites
- Docker Desktop running
- Container `drum-ai-api-1` exists (running or stopped)

---

## Option 1 — One command (if container has data from previous run)

Open PowerShell and run:

```powershell
docker start drum-ai-api-1; docker exec -it drum-ai-api-1 bash /backend/resume_benchmark.sh
```

Then copy results back to host:

```powershell
$OUT = "C:\Users\User\Downloads\掉比AI\benchmark_dataset\benchmark_results\py3_rule"
docker cp "drum-ai-api-1:/tmp/benchmark_dataset/benchmark_results/py3_rule/predictions/." "$OUT\predictions\"
docker cp "drum-ai-api-1:/tmp/benchmark_dataset/benchmark_results/py3_rule/reports/."     "$OUT\reports\"
docker cp "drum-ai-api-1:/tmp/benchmark_dataset/benchmark_results/py3_rule/summary.json"  "$OUT\summary.json"
docker cp "drum-ai-api-1:/tmp/benchmark_dataset/benchmark_results/py3_rule/plots/."       "$OUT\plots\"
```

---

## Option 2 — Full automated script (handles fresh container / missing data)

```powershell
cd C:\Users\User\Downloads\drum-ai
.\run_benchmark_resume.ps1
```

---

## What the script does
1. Detects whether `drum-ai-api-1` has `/tmp/benchmark_dataset/` intact
2. If yes: copies any missing partial predictions and resumes from song 21
3. If no: copies all 30 song folders (~150 MB) and partial predictions into the container
4. Runs `app.benchmark_suite` (skips songs 1-20 whose predictions exist)
5. Copies predictions, reports, summary.json, and plots back to host

## Expected output
```
C:\Users\User\Downloads\掉比AI\benchmark_dataset\benchmark_results\py3_rule\
    predictions\   30 JSON files
    reports\       30 JSON files
    summary.json
    plots\
        aggregate_confusion_matrix.png
```
