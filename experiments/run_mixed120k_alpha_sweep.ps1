param(
    [string]$Alphas = "0.0,0.05,0.1,0.2,0.3",
    [string]$Seeds = "11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89",
    [string]$Scenarios = "14A,14C",
    [switch]$SkipExisting
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$LogDir = Join-Path $ProjectRoot "results\logs\rl"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$LogPath = Join-Path $LogDir "mixed120k_alpha_sweep_$Timestamp.log"

function Invoke-PythonStep {
    param(
        [string]$Name,
        [string[]]$Arguments
    )

    $header = "===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') | $Name ====="
    Write-Host ""
    Write-Host $header
    Add-Content -Path $LogPath -Value ""
    Add-Content -Path $LogPath -Value $header
    Add-Content -Path $LogPath -Value ("py " + ($Arguments -join " "))

    $PreviousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & py @Arguments 2>&1 | Tee-Object -FilePath $LogPath -Append
    $ExitCode = $LASTEXITCODE
    $ErrorActionPreference = $PreviousErrorActionPreference

    if ($ExitCode -ne 0) {
        throw "Step failed with exit code ${ExitCode}: $Name"
    }
}

$SweepArgs = @(
    "experiments\run_alpha_sweep.py",
    "--policy", "mixed120k",
    "--alphas", "$Alphas",
    "--seeds", "$Seeds",
    "--scenarios", "$Scenarios"
)
if ($SkipExisting) {
    $SweepArgs += "--skip-existing"
}

Invoke-PythonStep "Run Mixed120k alpha sweep" $SweepArgs
Invoke-PythonStep "Plot Mixed120k alpha sweep" @(
    "analysis\plot_alpha_sweep.py",
    "--policy", "mixed120k"
)

Write-Host ""
Write-Host "Saved alpha sweep summary: results\tables\alpha_sweep_mixed120k_summary.csv"
Write-Host "Saved alpha sweep doc:     docs\alpha_sweep_mixed120k.md"
Write-Host "Saved alpha sweep plot:    results\plots\alpha_sweep\alpha_sweep_mixed120k.png"
Write-Host "Log path:                  $LogPath"
