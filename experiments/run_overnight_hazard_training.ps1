param(
    [int]$FineTuneSteps = 30000,
    [int]$ScratchSteps = 50000,
    [int]$FineTuneSeed = 31,
    [int]$ScratchSeed = 41,
    [string]$FineTuneRunName = "residual_sac_hazard_ft_30k",
    [string]$ScratchRunName = "residual_sac_hazard_scratch_50k",
    [string]$EvaluationSeeds = "11,13,17,19,23",
    [switch]$RunEvaluation,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$LogDir = Join-Path $ProjectRoot "results\logs\rl"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$LogPath = Join-Path $LogDir "overnight_hazard_training_$Timestamp.log"

function Write-LogHeader {
    param([string]$Message)
    $line = "===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | $Message ====="
    Write-Host ""
    Write-Host $line
    Add-Content -Path $LogPath -Value ""
    Add-Content -Path $LogPath -Value $line
}

function Invoke-PythonStep {
    param(
        [string]$Name,
        [string[]]$Arguments
    )

    Write-LogHeader $Name
    $commandText = "py " + ($Arguments -join " ")
    Write-Host $commandText
    Add-Content -Path $LogPath -Value $commandText

    if ($DryRun) {
        Write-Host "[DryRun] Skipping execution."
        Add-Content -Path $LogPath -Value "[DryRun] Skipping execution."
        return
    }

    $PreviousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & py @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
    $ExitCode = $LASTEXITCODE
    $ErrorActionPreference = $PreviousErrorActionPreference

    if ($ExitCode -ne 0) {
        throw "Step failed with exit code ${ExitCode}: $Name"
    }
}

Write-LogHeader "Overnight hazard training started"
Write-Host "Project root: $ProjectRoot"
Write-Host "Log path: $LogPath"
Add-Content -Path $LogPath -Value "Project root: $ProjectRoot"
Add-Content -Path $LogPath -Value "Log path: $LogPath"

Invoke-PythonStep "Check RL dependencies" @(
    "rl\train_residual_sac.py",
    "--check-deps"
)

Invoke-PythonStep "Fine-tune from residual_sac_50k on hazard-conditioned episodes" @(
    "experiments\train_hazard_finetune_30k.py",
    "--total-timesteps", "$FineTuneSteps",
    "--seed", "$FineTuneSeed",
    "--run-name", "$FineTuneRunName"
)

Invoke-PythonStep "Train hazard-conditioned SAC from scratch" @(
    "experiments\train_hazard_scratch_50k.py",
    "--total-timesteps", "$ScratchSteps",
    "--seed", "$ScratchSeed",
    "--run-name", "$ScratchRunName"
)

if ($RunEvaluation) {
    Invoke-PythonStep "Evaluate fine-tuned policy on 14A hazard eval" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "hazard_eval_ft30k",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "results\models\$FineTuneRunName.zip",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_dynamic.yaml"
    )

    Invoke-PythonStep "Evaluate fine-tuned policy on 14B mixed obstacle eval" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "mixed_obstacle_eval_ft30k",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "results\models\$FineTuneRunName.zip",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_mixed_obstacles.yaml"
    )

    Invoke-PythonStep "Evaluate fine-tuned policy on 14C multi-dynamic eval" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "multi_dynamic_eval_ft30k",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "results\models\$FineTuneRunName.zip",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_multi_dynamic.yaml"
    )

    Invoke-PythonStep "Evaluate scratch policy on 14A hazard eval" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "hazard_eval_scratch50k",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "results\models\$ScratchRunName.zip",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_dynamic.yaml"
    )

    Invoke-PythonStep "Evaluate scratch policy on 14B mixed obstacle eval" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "mixed_obstacle_eval_scratch50k",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "results\models\$ScratchRunName.zip",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_mixed_obstacles.yaml"
    )

    Invoke-PythonStep "Evaluate scratch policy on 14C multi-dynamic eval" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "multi_dynamic_eval_scratch50k",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "results\models\$ScratchRunName.zip",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_multi_dynamic.yaml"
    )
}

Write-LogHeader "Overnight hazard training completed"
Write-Host "Fine-tuned model: results\models\$FineTuneRunName.zip"
Write-Host "Scratch model:    results\models\$ScratchRunName.zip"
Write-Host "Log path:         $LogPath"
Add-Content -Path $LogPath -Value "Fine-tuned model: results\models\$FineTuneRunName.zip"
Add-Content -Path $LogPath -Value "Scratch model: results\models\$ScratchRunName.zip"
