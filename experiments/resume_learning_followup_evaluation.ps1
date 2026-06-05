param(
    [string]$EvaluationSeeds = "11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89",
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
$LogPath = Join-Path $LogDir "resume_learning_followup_eval_$Timestamp.log"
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

    $null = Invoke-PythonStep "Resume $VariantLabel on 14A single dynamic hazard" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "hazard_eval_$ScenarioPrefix",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "$ModelPath",
        "--residual-config", "$ResidualConfig",
        "--cbf-config", "configs\cbf_lookahead_dynamic.yaml",
        "--skip-existing"
    ) -AllowFailure

    $null = Invoke-PythonStep "Resume $VariantLabel on 14C two dynamic hazard" @(
        "experiments\run_hazard_eval_matrix.py",
        "--scenario-name", "multi_dynamic_eval_$ScenarioPrefix",
        "--seeds", "$EvaluationSeeds",
        "--model-path", "$ModelPath",
        "--residual-config", "$ResidualConfig",
        "--cbf-config", "configs\cbf_lookahead_multi_dynamic.yaml",
        "--skip-existing"
    ) -AllowFailure
}

Write-LogHeader "Resume learning follow-up evaluation started"
Write-Host "Project root: $ProjectRoot"
Write-Host "Log path: $LogPath"
Add-Content -Path $LogPath -Value "Project root: $ProjectRoot"
Add-Content -Path $LogPath -Value "Log path: $LogPath"

Invoke-EvalPair "CBF-burden fine-tuned policy" "cbf_burden_ft_mixed120k_50k" "results\models\residual_sac_cbf_burden_ft_mixed120k_50k.zip"
Invoke-EvalPair "14A fine-tuned policy" "mixed120k_ft_14a_30k" "results\models\residual_sac_mixed120k_ft_14a_30k.zip"

if (-not $SkipTop2) {
    Invoke-EvalPair "Top-2 obstacle scratch policy" "top2_mixed_scratch_80k" "results\models\residual_sac_top2_mixed_scratch_80k.zip" "configs\residual_rl_top2_hazard_eval.yaml"
}

$null = Invoke-PythonStep "Summarize learning follow-ups" @(
    "analysis\summarize_learning_followups.py"
) -AllowFailure

Write-LogHeader "Resume learning follow-up evaluation completed"
Write-Host "Summary doc: docs\learning_followups_comparison.md"
Write-Host "Summary csv: results\tables\learning_followups_comparison.csv"
Write-Host "Log path:    $LogPath"

if ($Failures.Count -gt 0) {
    Write-Host ""
    Write-Warning "Completed with $($Failures.Count) failure(s). See log: $LogPath"
    foreach ($failure in $Failures) {
        Write-Warning $failure
    }
    exit 1
}
