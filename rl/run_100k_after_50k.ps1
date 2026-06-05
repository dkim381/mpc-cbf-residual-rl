$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ModelDir = Join-Path $ProjectRoot "results\models"
$LogDir = Join-Path $ProjectRoot "results\logs\rl"
$Model50k = Join-Path $ModelDir "residual_sac_50k.zip"
$Model100k = Join-Path $ModelDir "residual_sac_100k.zip"
$WatcherLog = Join-Path $LogDir "auto_resume_100k_watcher.log"
$TrainStdout = Join-Path $LogDir "residual_sac_100k_train_stdout.log"
$TrainStderr = Join-Path $LogDir "residual_sac_100k_train_stderr.log"

New-Item -ItemType Directory -Force -Path $ModelDir, $LogDir | Out-Null
Set-Location $ProjectRoot

function Write-WatcherLog {
    param([string] $Message)
    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "$Timestamp $Message" | Tee-Object -FilePath $WatcherLog -Append | Out-Null
}

function Get-TrainingProcess {
    param([string] $RunName)
    Get-CimInstance Win32_Process |
        Where-Object {
            $_.CommandLine -like "*train_residual_sac.py*" -and
            $_.CommandLine -like "*$RunName*"
        }
}

function Wait-ForStableFile {
    param(
        [string] $Path,
        [int] $StableChecks = 3,
        [int] $SleepSeconds = 20
    )

    $LastLength = -1
    $StableCount = 0
    while ($StableCount -lt $StableChecks) {
        if (-not (Test-Path $Path)) {
            $StableCount = 0
            Start-Sleep -Seconds $SleepSeconds
            continue
        }

        $CurrentLength = (Get-Item $Path).Length
        if ($CurrentLength -gt 0 -and $CurrentLength -eq $LastLength) {
            $StableCount += 1
        } else {
            $StableCount = 0
            $LastLength = $CurrentLength
        }
        Start-Sleep -Seconds $SleepSeconds
    }
}

Write-WatcherLog "Watcher started. Waiting for $Model50k"

if (Test-Path $Model100k) {
    Write-WatcherLog "100k model already exists. Nothing to do: $Model100k"
    exit 0
}

if (Get-TrainingProcess -RunName "residual_sac_100k") {
    Write-WatcherLog "100k training process is already running. Nothing to do."
    exit 0
}

while (-not (Test-Path $Model50k)) {
    Start-Sleep -Seconds 60
}

Write-WatcherLog "Detected 50k model. Waiting for file to become stable."
Wait-ForStableFile -Path $Model50k

while (Get-TrainingProcess -RunName "residual_sac_50k") {
    Write-WatcherLog "50k training process still running. Waiting before 100k resume."
    Start-Sleep -Seconds 30
}

if (Test-Path $Model100k) {
    Write-WatcherLog "100k model already exists after wait. Nothing to do: $Model100k"
    exit 0
}

if (Get-TrainingProcess -RunName "residual_sac_100k") {
    Write-WatcherLog "100k training process started elsewhere. Nothing to do."
    exit 0
}

$Py = (Get-Command py.exe).Source
$Arguments = @(
    "rl\train_residual_sac.py",
    "--run-name", "residual_sac_100k",
    "--load-model", "results\models\residual_sac_50k.zip",
    "--total-timesteps", "50000",
    "--batch-size", "128",
    "--buffer-size", "100000",
    "--log-interval", "10",
    "--verbose", "1"
)

Write-WatcherLog "Starting 100k resume training."
$Process = Start-Process `
    -FilePath $Py `
    -ArgumentList $Arguments `
    -WorkingDirectory $ProjectRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $TrainStdout `
    -RedirectStandardError $TrainStderr `
    -PassThru

Write-WatcherLog "100k process started. PID=$($Process.Id)"
$Process.WaitForExit()
Write-WatcherLog "100k process exited. ExitCode=$($Process.ExitCode)"

if (Test-Path $Model100k) {
    Write-WatcherLog "100k model saved: $Model100k"
} else {
    Write-WatcherLog "100k model was not found after process exit. Check stderr: $TrainStderr"
    exit 1
}
