#!/bin/bash
# =============================================================================
# Drum AI Benchmark Resume Script
# Runs INSIDE the drum-ai-api-1 Docker container via:
#   docker exec -it drum-ai-api-1 bash /backend/resume_benchmark.sh
#
# Handles two cases:
#   A) Container still has /tmp/benchmark_dataset/ from the previous run
#      → copies any missing partial predictions and resumes
#   B) Container is fresh (dataset was removed)
#      → exits early with clear instructions to run run_benchmark_resume.ps1
# =============================================================================
set -euo pipefail

DATASET="/tmp/benchmark_dataset"
OUTPUT="$DATASET/benchmark_results/py3_rule"

echo "============================================================"
echo " Drum AI Benchmark Resume"
echo "============================================================"

# ---- Check whether the dataset is already in the container ----------------
if [ ! -d "$DATASET" ] || [ -z "$(ls -A $DATASET 2>/dev/null)" ]; then
    echo ""
    echo "ERROR: Dataset not found at $DATASET inside the container."
    echo ""
    echo "The previous run's data was cleaned up. Run the full PowerShell script:"
    echo "  .\run_benchmark_resume.ps1"
    echo "from C:\Users\User\Downloads\drum-ai\ on the Windows host instead."
    echo "(That script copies the dataset into the container for you.)"
    exit 1
fi

echo "Dataset     : $DATASET"
echo "Output dir  : $OUTPUT"
echo ""

# ---- Ensure output dirs exist ----------------------------------------------
mkdir -p "$OUTPUT/predictions"
mkdir -p "$OUTPUT/reports"
mkdir -p "$OUTPUT/stems"
mkdir -p "$OUTPUT/plots"

# ---- Count what's already done ---------------------------------------------
PRED_COUNT=$(ls "$OUTPUT/predictions/" 2>/dev/null | wc -l || echo 0)
echo "Predictions already in output dir: $PRED_COUNT"

# ---- If container was restarted, partial predictions may be missing.
#      They were synced to the host at benchmark_results/py3_rule_partial/.
#      Restore them from that host-synced location if accessible, otherwise
#      the benchmark will re-transcribe those songs (safe but slower).
PARTIAL_IN_CONTAINER="$DATASET/benchmark_results/py3_rule_partial/predictions"
if [ "$PRED_COUNT" -lt 20 ] && [ -d "$PARTIAL_IN_CONTAINER" ]; then
    echo "Restoring partial predictions from py3_rule_partial..."
    cp -n "$PARTIAL_IN_CONTAINER/"* "$OUTPUT/predictions/" 2>/dev/null || true
    PRED_COUNT=$(ls "$OUTPUT/predictions/" | wc -l)
    echo "Predictions after restore: $PRED_COUNT"
fi

if [ "$PRED_COUNT" -eq 0 ]; then
    echo "WARNING: No partial predictions found. All 30 songs will be transcribed from scratch."
    echo "         This may take 60-90 minutes depending on GPU speed."
elif [ "$PRED_COUNT" -ge 20 ]; then
    echo "OK: Will reuse $PRED_COUNT existing predictions, process remainder."
else
    echo "WARNING: Only $PRED_COUNT predictions found (expected 20). Some songs may be re-transcribed."
fi
echo ""

# ---- Set LD_LIBRARY_PATH (ENV already set in Dockerfile, being explicit) ---
export LD_LIBRARY_PATH="/usr/local/lib/python3.11/site-packages/nvidia/cu13/lib:\
/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:\
/usr/local/lib/python3.11/site-packages/nvidia/nccl/lib:\
/usr/local/lib/python3.11/site-packages/nvidia/nvshmem/lib:\
/usr/local/lib/python3.11/site-packages/nvidia/cusparselt/lib:${LD_LIBRARY_PATH:-}"

# ---- Run the benchmark suite -----------------------------------------------
# No --overwrite-predictions: reuse existing prediction JSONs
echo "Starting benchmark suite (this will take a while for songs without predictions)..."
cd /backend
PYTHONUNBUFFERED=1 python3 -u -m app.benchmark_suite \
    "$DATASET" \
    --backend rule \
    --group-hihats \
    --output-dir "$OUTPUT"

# ---- Final status ----------------------------------------------------------
echo ""
echo "============================================================"
echo " Benchmark Complete"
echo "============================================================"
PRED_FINAL=$(ls "$OUTPUT/predictions/" 2>/dev/null | wc -l || echo 0)
REP_FINAL=$(ls  "$OUTPUT/reports/"     2>/dev/null | wc -l || echo 0)
SUMMARY_OK="MISSING"
PLOT_OK="MISSING"
[ -f "$OUTPUT/summary.json" ]                             && SUMMARY_OK="EXISTS"
[ -f "$OUTPUT/plots/aggregate_confusion_matrix.png" ]     && PLOT_OK="EXISTS"

echo "Predictions : $PRED_FINAL / 30"
echo "Reports     : $REP_FINAL / 30"
echo "summary.json: $SUMMARY_OK"
echo "Plot PNG    : $PLOT_OK"

if [ -f "$OUTPUT/summary.json" ]; then
    echo ""
    echo "Macro averages (aggregate over all $PRED_FINAL songs):"
    python3 -c "
import json
s = json.load(open('$OUTPUT/summary.json'))
m = s.get('macro_avg', {})
print(f\"  Precision : {m.get('precision', 'N/A')}\")
print(f\"  Recall    : {m.get('recall', 'N/A')}\")
print(f\"  F1        : {m.get('f1', 'N/A')}\")
print(f\"  Songs     : {s.get('song_count', 'N/A')}\")
"
fi
