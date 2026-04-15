# =============================================================================
# Drum AI Benchmark Resume - PowerShell Orchestration Script
# Run this from PowerShell in C:\Users\User\Downloads\drum-ai\
#
# Preferred path (APPROACH A): docker exec into the running drum-ai-api-1
#   container, which already has the Demucs model cached.
# Fallback (APPROACH B): docker run a fresh container from the same image
#   (will download Demucs model ~300MB on first use).
# =============================================================================
$ErrorActionPreference = "Stop"

# --- Configuration ---
$CONTAINER       = "drum-ai-api-1"
$DATASET_HOST    = "C:\Users\User\Downloads\掉比AI\benchmark_dataset"
$PARTIAL_HOST    = "$DATASET_HOST\benchmark_results\py3_rule_partial"
$OUTPUT_HOST     = "$DATASET_HOST\benchmark_results\py3_rule"
$BACKEND_HOST    = "C:\Users\User\Downloads\drum-ai\backend"
$BENCH_SCRIPT    = "/backend/resume_benchmark.sh"   # path inside container

Write-Host "============================================================" -ForegroundColor Green
Write-Host " Drum AI Benchmark Resume" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host "Dataset : $DATASET_HOST"
Write-Host "Output  : $OUTPUT_HOST"
Write-Host ""

# ----------------------------------------------------------------
# Step 0 – Verify Docker is available
# ----------------------------------------------------------------
try { docker info | Out-Null } catch {
    Write-Error "Docker is not running or not available in PATH. Start Docker Desktop and try again."
    exit 1
}

# ----------------------------------------------------------------
# Step 1 – Prepare output directory on the HOST with partial results
# ----------------------------------------------------------------
Write-Host "[Step 1] Setting up output directory on host..." -ForegroundColor Cyan

$dirs = @("$OUTPUT_HOST\predictions", "$OUTPUT_HOST\reports", "$OUTPUT_HOST\stems", "$OUTPUT_HOST\plots")
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

# Copy partial predictions if not already there
$existingPreds = (Get-ChildItem "$OUTPUT_HOST\predictions" -ErrorAction SilentlyContinue).Count
if ($existingPreds -lt 20) {
    Write-Host "  Copying partial predictions from py3_rule_partial..." -ForegroundColor Yellow
    Copy-Item "$PARTIAL_HOST\predictions\*" "$OUTPUT_HOST\predictions\" -Force
    Copy-Item "$PARTIAL_HOST\reports\*"     "$OUTPUT_HOST\reports\"     -Force
}
$predCount = (Get-ChildItem "$OUTPUT_HOST\predictions").Count
Write-Host "  Predictions in output dir: $predCount" -ForegroundColor Gray

# ----------------------------------------------------------------
# Step 2 – Choose approach: exec into running container (A) or docker run (B)
# ----------------------------------------------------------------
$useExec = $false
$running = docker ps --filter "name=^${CONTAINER}$" --format "{{.Names}}" 2>$null
if ($running -match $CONTAINER) {
    $useExec = $true
    Write-Host "[Step 2] Container $CONTAINER is running → using docker exec (model cache preserved)." -ForegroundColor Green
} else {
    Write-Host "[Step 2] Container $CONTAINER is NOT running → will use docker run." -ForegroundColor Yellow
}

# ----------------------------------------------------------------
# APPROACH A: docker exec (running container, cached Demucs model)
# ----------------------------------------------------------------
if ($useExec) {
    Write-Host ""
    Write-Host "[Approach A] Copying dataset into container..." -ForegroundColor Cyan

    # Create directories inside container
    docker exec $CONTAINER bash -c "mkdir -p /tmp/benchmark_dataset/benchmark_results/py3_rule/predictions /tmp/benchmark_dataset/benchmark_results/py3_rule/reports /tmp/benchmark_dataset/benchmark_results/py3_rule/stems /tmp/benchmark_dataset/benchmark_results/py3_rule/plots"

    # Copy manifest
    Write-Host "  Copying manifest.json..." -ForegroundColor Gray
    docker cp "$DATASET_HOST\manifest.json" "${CONTAINER}:/tmp/benchmark_dataset/manifest.json"

    # Copy each of the 30 song directories (audio + ground_truth only, skip benchmark_results)
    $songs = Get-ChildItem $DATASET_HOST -Directory | Where-Object { $_.Name -ne "benchmark_results" }
    $total = $songs.Count
    $i = 0
    foreach ($song in $songs) {
        $i++
        Write-Host "  [$i/$total] Copying $($song.Name)..." -ForegroundColor Gray
        docker cp $song.FullName "${CONTAINER}:/tmp/benchmark_dataset/"
    }
    Write-Host "  All $total song directories copied." -ForegroundColor Green

    # Copy partial predictions into container so benchmark skips songs 1-20
    Write-Host "  Copying partial predictions (songs 1-20) into container..." -ForegroundColor Gray
    docker cp "$OUTPUT_HOST\predictions" "${CONTAINER}:/tmp/benchmark_dataset/benchmark_results/py3_rule/"
    Write-Host "  Done." -ForegroundColor Green

    # Run the benchmark script inside the container
    Write-Host ""
    Write-Host "[Running] Benchmark (songs 21-30 will be transcribed, 1-20 reused)..." -ForegroundColor Yellow
    docker exec -it $CONTAINER bash $BENCH_SCRIPT

    # Copy results back to host
    Write-Host ""
    Write-Host "[Copying back] Extracting results from container..." -ForegroundColor Cyan
    docker cp "${CONTAINER}:/tmp/benchmark_dataset/benchmark_results/py3_rule/predictions/." "$OUTPUT_HOST\predictions\"
    docker cp "${CONTAINER}:/tmp/benchmark_dataset/benchmark_results/py3_rule/reports/."     "$OUTPUT_HOST\reports\"
    docker cp "${CONTAINER}:/tmp/benchmark_dataset/benchmark_results/py3_rule/summary.json"  "$OUTPUT_HOST\summary.json"
    docker cp "${CONTAINER}:/tmp/benchmark_dataset/benchmark_results/py3_rule/plots/."       "$OUTPUT_HOST\plots\"
    Write-Host "  Results copied to $OUTPUT_HOST" -ForegroundColor Green
}

# ----------------------------------------------------------------
# APPROACH B: docker run (fresh container, may download Demucs model)
# ----------------------------------------------------------------
else {
    # Get image hash from stopped or running container
    $IMAGE = (docker inspect $CONTAINER --format "{{.Image}}" 2>$null).Trim()
    if (-not $IMAGE) {
        Write-Error "Cannot determine image from container $CONTAINER. Make sure the container has been built at least once."
        exit 1
    }
    Write-Host "[Approach B] Using image: $IMAGE" -ForegroundColor Cyan
    Write-Host "  NOTE: Demucs model (~300MB) may need to be downloaded on first use." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "[Running] docker run with volume mounts (output writes directly to host)..." -ForegroundColor Yellow
    Write-Host "  Dataset mount : $DATASET_HOST -> /tmp/benchmark_dataset" -ForegroundColor Gray
    Write-Host "  Backend mount : $BACKEND_HOST -> /backend" -ForegroundColor Gray
    Write-Host ""

    # Volume-mount the dataset and backend; output goes directly to host filesystem
    docker run --rm --gpus all `
        -v "${DATASET_HOST}:/tmp/benchmark_dataset" `
        -v "${BACKEND_HOST}:/backend" `
        -w "/backend" `
        -e "PYTHONUNBUFFERED=1" `
        $IMAGE `
        bash "/backend/resume_benchmark.sh"

    Write-Host "Results are at $OUTPUT_HOST (written directly by docker run)." -ForegroundColor Green
}

# ----------------------------------------------------------------
# Step 3 – Final verification
# ----------------------------------------------------------------
Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host " Final Verification" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green

$predFinal    = (Get-ChildItem "$OUTPUT_HOST\predictions" -ErrorAction SilentlyContinue).Count
$repFinal     = (Get-ChildItem "$OUTPUT_HOST\reports"     -ErrorAction SilentlyContinue).Count
$hasSummary   = Test-Path "$OUTPUT_HOST\summary.json"
$hasPlot      = Test-Path "$OUTPUT_HOST\plots\aggregate_confusion_matrix.png"

Write-Host "Predictions : $predFinal / 30" -ForegroundColor $(if ($predFinal -eq 30) { "Green" } else { "Red" })
Write-Host "Reports     : $repFinal / 30"  -ForegroundColor $(if ($repFinal  -eq 30) { "Green" } else { "Red" })
Write-Host "summary.json: $(if ($hasSummary) { 'EXISTS' } else { 'MISSING' })" -ForegroundColor $(if ($hasSummary) { "Green" } else { "Red" })
Write-Host "Plot PNG    : $(if ($hasPlot)    { 'EXISTS' } else { 'MISSING' })" -ForegroundColor $(if ($hasPlot)    { "Green" } else { "Red" })

if ($hasSummary) {
    $summary = Get-Content "$OUTPUT_HOST\summary.json" | ConvertFrom-Json
    $m = $summary.macro_avg
    Write-Host ""
    Write-Host "Macro Averages (aggregate over all 30 songs):" -ForegroundColor Yellow
    Write-Host "  Precision : $($m.precision)"
    Write-Host "  Recall    : $($m.recall)"
    Write-Host "  F1        : $($m.f1)"
}

if ($predFinal -eq 30 -and $repFinal -eq 30 -and $hasSummary -and $hasPlot) {
    Write-Host ""
    Write-Host "All validation checks PASSED." -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "Some checks FAILED. Review the output above." -ForegroundColor Red
}
