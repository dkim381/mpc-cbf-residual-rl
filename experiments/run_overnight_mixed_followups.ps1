param(
    [int]$MixedFineTuneSteps = 50000,
    [int]$MixedScratchSteps = 120000,
    [int]$MixedFineTuneSeed = 71,
    [int]$MixedScratchSeed = 73,
    [string]$MixedFineTuneRunName = "residual_sac_mixed_ft_from_hazard_scratch_50k",
    [string]$MixedScratchRunName = "residual_sac_mixed_curriculum_scratch_120k",
    [string]$FineTuneLoadModel = "results\models\residual_sac_hazard_scratch_50k.zip",
    [string]$EvaluationSeeds = "11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89",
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
$LogPath = Join-Path $LogDir "overnight_mixed_followups_$Timestamp.log"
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
        [string]$ModelPath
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
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_dynamic.yaml"
    ) -AllowFailure

    $null = Invoke-PythonStep "Evaluate $VariantLabel on 14C two dynamic hazard" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "multi_dynamic_eval_$ScenarioPrefix",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "$ModelPath",
        "--residual-config", "configs\residual_rl_hazard_eval.yaml",
        "--cbf-config", "configs\cbf_lookahead_multi_dynamic.yaml"
    ) -AllowFailure
}

Write-LogHeader "Overnight mixed follow-up experiments started"
Write-Host "Project root: $ProjectRoot"
Write-Host "Log path: $LogPath"
Add-Content -Path $LogPath -Value "Project root: $ProjectRoot"
Add-Content -Path $LogPath -Value "Log path: $LogPath"

$null = Invoke-PythonStep "Check RL dependencies" @(
    "rl\train_residual_sac.py",
    "--check-deps"
)

$null = Invoke-PythonStep "Fine-tune hazard scratch policy on mixed curriculum" @(
    "experiments\train_mixed_curriculum_finetune_50k.py",
    "--total-timesteps", "$MixedFineTuneSteps",
    "--seed", "$MixedFineTuneSeed",
    "--run-name", "$MixedFineTuneRunName",
    "--load-model", "$FineTuneLoadModel"
) -AllowFailure

$null = Invoke-PythonStep "Train mixed curriculum scratch policy longer" @(
    "experiments\train_mixed_curriculum_scratch_60k.py",
    "--total-timesteps", "$MixedScratchSteps",
    "--seed", "$MixedScratchSeed",
    "--run-name", "$MixedScratchRunName"
) -AllowFailure

if (-not $SkipEvaluation) {
    Invoke-EvalPair "Mixed fine-tuned policy" "mixed_ft_from_hazard_scratch_50k" "results\models\$MixedFineTuneRunName.zip"
    Invoke-EvalPair "Mixed scratch 120k policy" "mixed_curriculum_scratch_120k" "results\models\$MixedScratchRunName.zip"

    $null = Invoke-PythonStep "Summarize mixed follow-up training" @(
        "analysis\summarize_mixed_followup_training.py"
    ) -AllowFailure
}

Write-LogHeader "Overnight mixed follow-up experiments completed"
Write-Host "Mixed fine-tuned model:  results\models\$MixedFineTuneRunName.zip"
Write-Host "Mixed scratch 120k model: results\models\$MixedScratchRunName.zip"
Write-Host "Log path:                $LogPath"
Add-Content -Path $LogPath -Value "Mixed fine-tuned model: results\models\$MixedFineTuneRunName.zip"
Add-Content -Path $LogPath -Value "Mixed scratch 120k model: results\models\$MixedScratchRunName.zip"

if ($Failures.Count -gt 0) {
    Write-Host ""
    Write-Warning "Completed with $($Failures.Count) failure(s). See log: $LogPath"
    foreach ($failure in $Failures) {
        Write-Warning $failure
    }
    exit 1
}
