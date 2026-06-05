param(
    [int]$Scratch14CSteps = 50000,
    [int]$FineTune14CSteps = 30000,
    [int]$MixedCurriculumSteps = 60000,
    [int]$Scratch14CSeed = 53,
    [int]$FineTune14CSeed = 59,
    [int]$MixedCurriculumSeed = 61,
    [string]$Scratch14CRunName = "residual_sac_14c_scratch_50k",
    [string]$FineTune14CRunName = "residual_sac_14c_ft_from_hazard_scratch_30k",
    [string]$MixedCurriculumRunName = "residual_sac_mixed_curriculum_scratch_60k",
    [string]$FineTuneLoadModel = "results\models\residual_sac_hazard_scratch_50k.zip",
    [string]$EvaluationSeeds = "11,13,17,19,23",
    [switch]$SkipEvaluation,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$LogDir = Join-Path $ProjectRoot "results\logs\rl"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$LogPath = Join-Path $LogDir "overnight_training_variants_$Timestamp.log"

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

function Invoke-EvalPair {
    param(
        [string]$VariantLabel,
        [string]$ScenarioPrefix,
        [string]$ModelPath
    )

    Invoke-PythonStep "Evaluate $VariantLabel on 14A single dynamic hazard" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "hazard_eval_$ScenarioPrefix",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "$ModelPath",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_dynamic.yaml"
    )

    Invoke-PythonStep "Evaluate $VariantLabel on 14C two dynamic hazard" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "multi_dynamic_eval_$ScenarioPrefix",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "$ModelPath",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_multi_dynamic.yaml"
    )
}

Write-LogHeader "Overnight training variants started"
Write-Host "Project root: $ProjectRoot"
Write-Host "Log path: $LogPath"
Add-Content -Path $LogPath -Value "Project root: $ProjectRoot"
Add-Content -Path $LogPath -Value "Log path: $LogPath"

Invoke-PythonStep "Check RL dependencies" @(
    "rl\train_residual_sac.py",
    "--check-deps"
)

Invoke-PythonStep "Train 14C scratch residual SAC" @(
    "experiments\train_14c_scratch_50k.py",
    "--total-timesteps", "$Scratch14CSteps",
    "--seed", "$Scratch14CSeed",
    "--run-name", "$Scratch14CRunName"
)

Invoke-PythonStep "Fine-tune hazard scratch policy on 14C" @(
    "experiments\train_14c_finetune_30k.py",
    "--total-timesteps", "$FineTune14CSteps",
    "--seed", "$FineTune14CSeed",
    "--run-name", "$FineTune14CRunName",
    "--load-model", "$FineTuneLoadModel"
)

Invoke-PythonStep "Train mixed 14A/14C curriculum residual SAC" @(
    "experiments\train_mixed_curriculum_scratch_60k.py",
    "--total-timesteps", "$MixedCurriculumSteps",
    "--seed", "$MixedCurriculumSeed",
    "--run-name", "$MixedCurriculumRunName"
)

if (-not $SkipEvaluation) {
    Invoke-EvalPair "14C scratch policy" "14c_scratch" "results\models\$Scratch14CRunName.zip"
    Invoke-EvalPair "14C fine-tuned policy" "14c_ft" "results\models\$FineTune14CRunName.zip"
    Invoke-EvalPair "Mixed curriculum policy" "mixed_scratch" "results\models\$MixedCurriculumRunName.zip"

    Invoke-PythonStep "Summarize training variants" @(
        "analysis\summarize_training_variants.py"
    )
}

Write-LogHeader "Overnight training variants completed"
Write-Host "14C scratch model:     results\models\$Scratch14CRunName.zip"
Write-Host "14C fine-tuned model:  results\models\$FineTune14CRunName.zip"
Write-Host "Mixed curriculum model: results\models\$MixedCurriculumRunName.zip"
Write-Host "Log path:              $LogPath"
Add-Content -Path $LogPath -Value "14C scratch model: results\models\$Scratch14CRunName.zip"
Add-Content -Path $LogPath -Value "14C fine-tuned model: results\models\$FineTune14CRunName.zip"
Add-Content -Path $LogPath -Value "Mixed curriculum model: results\models\$MixedCurriculumRunName.zip"
