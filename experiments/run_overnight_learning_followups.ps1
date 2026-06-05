param(
    [int]$CbfBurdenSteps = 50000,
    [int]$FineTune14ASteps = 30000,
    [int]$Top2Steps = 80000,
    [int]$CbfBurdenSeed = 97,
    [int]$FineTune14ASeed = 101,
    [int]$Top2Seed = 109,
    [string]$CbfBurdenRunName = "residual_sac_cbf_burden_ft_mixed120k_50k",
    [string]$FineTune14ARunName = "residual_sac_mixed120k_ft_14a_30k",
    [string]$Top2RunName = "residual_sac_top2_mixed_scratch_80k",
    [string]$LoadModel = "results\models\residual_sac_mixed_curriculum_scratch_120k.zip",
    [string]$EvaluationSeeds = "11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89",
    [switch]$SkipEvaluation,
    [switch]$SkipTop2,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$LogDir = Join-Path $ProjectRoot "results\logs\rl"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$LogPath = Join-Path $LogDir "overnight_learning_followups_$Timestamp.log"
$Failures = New-Object System.Collections.Generic.List[string]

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
        [string[]]$Arguments,
        [switch]$AllowFailure
    )

    Write-LogHeader $Name
    $commandText = "py " + ($Arguments -join " ")
    Write-Host $commandText
    Add-Content -Path $LogPath -Value $commandText

    if ($DryRun) {
        Write-Host "[DryRun] Skipping execution."
        Add-Content -Path $LogPath -Value "[DryRun] Skipping execution."
        return $true
    }

    $PreviousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & py @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
    $ExitCode = $LASTEXITCODE
    $ErrorActionPreference = $PreviousErrorActionPreference

    if ($ExitCode -ne 0) {
        $message = "Step failed with exit code ${ExitCode}: $Name"
        Add-Content -Path $LogPath -Value $message
        if ($AllowFailure) {
            Write-Warning $message
            $Failures.Add($message)
            return $false
        }
        throw $message
    }
    return $true
}

function Invoke-EvalPair {
    param(
        [string]$VariantLabel,
        [string]$ScenarioPrefix,
        [string]$ModelPath,
        [string]$ResidualConfig = "configs\residual_rl_hazard_eval.yaml"
    )

    if (-not $DryRun -and -not (Test-Path $ModelPath)) {
        $message = "Skipping evaluation for ${VariantLabel}; model not found: $ModelPath"
        Write-Warning $message
        Add-Content -Path $LogPath -Value $message
        $Failures.Add($message)
        return
    }

    $null = Invoke-PythonStep "Evaluate $VariantLabel on 14A single dynamic hazard" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "hazard_eval_$ScenarioPrefix",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "$ModelPath",
        "--residual-config", "$ResidualConfig",
        "--cbf-config", "configs\cbf_lookahead_dynamic.yaml"
    ) -AllowFailure

    $null = Invoke-PythonStep "Evaluate $VariantLabel on 14C two dynamic hazard" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "multi_dynamic_eval_$ScenarioPrefix",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "$ModelPath",
        "--residual-config", "$ResidualConfig",
        "--cbf-config", "configs\cbf_lookahead_multi_dynamic.yaml"
    ) -AllowFailure
}

Write-LogHeader "Overnight learning follow-up experiments started"
Write-Host "Project root: $ProjectRoot"
Write-Host "Log path: $LogPath"
Add-Content -Path $LogPath -Value "Project root: $ProjectRoot"
Add-Content -Path $LogPath -Value "Log path: $LogPath"

$null = Invoke-PythonStep "Check RL dependencies" @(
    "rl\train_residual_sac.py",
    "--check-deps"
)

$null = Invoke-PythonStep "Fine-tune Mixed120k with stronger CBF-burden reward" @(
    "experiments\train_cbf_burden_mixed_finetune_50k.py",
    "--total-timesteps", "$CbfBurdenSteps",
    "--seed", "$CbfBurdenSeed",
    "--run-name", "$CbfBurdenRunName",
    "--load-model", "$LoadModel"
) -AllowFailure

$null = Invoke-PythonStep "Fine-tune Mixed120k on 14A single dynamic hazard" @(
    "experiments\train_mixed120k_finetune_14a_30k.py",
    "--total-timesteps", "$FineTune14ASteps",
    "--seed", "$FineTune14ASeed",
    "--run-name", "$FineTune14ARunName",
    "--load-model", "$LoadModel"
) -AllowFailure

if (-not $SkipTop2) {
    $null = Invoke-PythonStep "Train top-2 obstacle mixed curriculum policy from scratch" @(
        "experiments\train_top2_mixed_curriculum_scratch_80k.py",
        "--total-timesteps", "$Top2Steps",
        "--seed", "$Top2Seed",
        "--run-name", "$Top2RunName"
    ) -AllowFailure
}

if (-not $SkipEvaluation) {
    Invoke-EvalPair "CBF-burden fine-tuned policy" "cbf_burden_ft_mixed120k_50k" "results\models\$CbfBurdenRunName.zip"
    Invoke-EvalPair "14A fine-tuned policy" "mixed120k_ft_14a_30k" "results\models\$FineTune14ARunName.zip"
    if (-not $SkipTop2) {
        Invoke-EvalPair "Top-2 obstacle scratch policy" "top2_mixed_scratch_80k" "results\models\$Top2RunName.zip" "configs\residual_rl_top2_hazard_eval.yaml"
    }

    $null = Invoke-PythonStep "Summarize learning follow-ups" @(
        "analysis\summarize_learning_followups.py"
    ) -AllowFailure
}

Write-LogHeader "Overnight learning follow-up experiments completed"
Write-Host "CBF-burden model: results\models\$CbfBurdenRunName.zip"
Write-Host "14A fine-tuned model: results\models\$FineTune14ARunName.zip"
Write-Host "Top-2 obstacle model: results\models\$Top2RunName.zip"
Write-Host "Log path: $LogPath"
Add-Content -Path $LogPath -Value "CBF-burden model: results\models\$CbfBurdenRunName.zip"
Add-Content -Path $LogPath -Value "14A fine-tuned model: results\models\$FineTune14ARunName.zip"
Add-Content -Path $LogPath -Value "Top-2 obstacle model: results\models\$Top2RunName.zip"

if ($Failures.Count -gt 0) {
    Write-Host ""
    Write-Warning "Completed with $($Failures.Count) failure(s). See log: $LogPath"
    foreach ($failure in $Failures) {
        Write-Warning $failure
    }
    exit 1
}
