param(
    [string]$DatasetDir = "C:\Users\User\Downloads\掉比AI\benchmark_dataset",
    [ValidateSet("rule", "crnn")]
    [string]$Backend = "rule",
    [string]$Checkpoint = "",
    [switch]$SkipBuild,
    [switch]$NoOverwritePredictions
)

$ErrorActionPreference = "Stop"

function Assert-DockerReady {
    docker info *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Desktop is not running. Start Docker Desktop first."
    }
}

function Assert-PathExists([string]$PathToCheck, [string]$Label) {
    if (-not (Test-Path -LiteralPath $PathToCheck)) {
        throw "$Label not found: $PathToCheck"
    }
}

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$DatasetFullPath = (Resolve-Path -LiteralPath $DatasetDir).Path

Assert-PathExists $DatasetFullPath "Benchmark dataset"
Assert-PathExists (Join-Path $DatasetFullPath "manifest.json") "Benchmark manifest"

$checkpointContainerPath = ""
$extraVolumes = @()

if ($Backend -eq "crnn" -and [string]::IsNullOrWhiteSpace($Checkpoint)) {
    $Checkpoint = Join-Path $RepoRoot "backend\checkpoints\best_model.pt"
}

if ($Backend -eq "crnn") {
    $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
    Assert-PathExists $Checkpoint "CRNN checkpoint"

    $defaultCheckpointRoot = (Resolve-Path -LiteralPath (Join-Path $RepoRoot "backend")).Path
    if ($Checkpoint.StartsWith($defaultCheckpointRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        $relativeCheckpoint = $Checkpoint.Substring($defaultCheckpointRoot.Length).TrimStart('\')
        $checkpointContainerPath = "/backend/" + ($relativeCheckpoint -replace "\\", "/")
    }
    else {
        $checkpointParent = Split-Path -Parent $Checkpoint
        $checkpointName = Split-Path -Leaf $Checkpoint
        $extraVolumes += @("-v", "${checkpointParent}:/external_checkpoint")
        $checkpointContainerPath = "/external_checkpoint/$checkpointName"
    }
}

Assert-DockerReady

Push-Location $RepoRoot
try {
    if (-not $SkipBuild) {
        Write-Host "Building backend image..."
        docker compose build api
        if ($LASTEXITCODE -ne 0) {
            throw "docker compose build api failed."
        }
    }

    $containerDataset = "/benchmark_dataset"
    $commandParts = @(
        "python", "-m", "app.benchmark_suite",
        $containerDataset,
        "--backend", $Backend,
        "--group-hihats",
        "--output-dir", "$containerDataset/benchmark_results/$Backend"
    )

    if (-not $NoOverwritePredictions) {
        $commandParts += "--overwrite-predictions"
    }

    if ($Backend -eq "crnn") {
        $commandParts += @("--checkpoint", $checkpointContainerPath)
    }

    $dockerArgs = @(
        "compose", "run", "--rm", "--no-deps",
        "-v", "${DatasetFullPath}:${containerDataset}"
    ) + $extraVolumes + @(
        "api"
    ) + $commandParts

    Write-Host "Running benchmark in Docker..."
    & docker @dockerArgs

    if ($LASTEXITCODE -ne 0) {
        throw "Benchmark run failed."
    }

    $resultDir = Join-Path $DatasetFullPath "benchmark_results\$Backend"
    Write-Host ""
    Write-Host "Benchmark finished."
    Write-Host "Results:"
    Write-Host "  $resultDir"
    Write-Host "  $(Join-Path $resultDir 'summary.json')"
}
finally {
    Pop-Location
}
