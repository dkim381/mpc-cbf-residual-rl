param(
    [ValidateSet(
        "list",
        "figure8_direct",
        "mpc_circle",
        "mpc_lane_change",
        "v1_center_static",
        "v15_center_bias",
        "v2_lookahead_static",
        "v3_late_detection",
        "14a_mpc_only",
        "14a_mpc_cbf",
        "14a_mixed120k_alpha020",
        "14a_mixed120k_alpha030",
        "14b_mixed120k",
        "14c_mpc_cbf_seed31",
        "14c_mixed120k_seed31",
        "14c_top2_seed31",
        "14c_cbf_burden_seed31"
    )]
    [string]$Preset = "list",

    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
Set-Location $ProjectRoot

function Invoke-LiveCommand {
    param(
        [string[]]$ArgsList,
        [bool]$SupportsDryRun = $true,
        [bool]$SupportsNoLog = $true
    )

    if ($DryRun -and $SupportsDryRun) {
        $ArgsList += @("--dry-run", "--max-steps", "5", "--print-every", "1")
        if ($SupportsNoLog) {
            $ArgsList += @("--no-log")
        }
    }
    elseif ($DryRun -and -not $SupportsDryRun) {
        Write-Host "DryRun is not supported by this preset; running the preset command as-is." -ForegroundColor Yellow
    }

    Write-Host ""
    Write-Host "py $($ArgsList -join ' ')" -ForegroundColor Cyan
    & py @ArgsList
}

if ($Preset -eq "list") {
    Write-Host "Available visual presets:" -ForegroundColor Yellow
    Write-Host "  figure8_direct"
    Write-Host "  mpc_circle, mpc_lane_change"
    Write-Host "  v1_center_static, v15_center_bias, v2_lookahead_static, v3_late_detection"
    Write-Host "  14a_mpc_only, 14a_mpc_cbf, 14a_mixed120k_alpha020, 14a_mixed120k_alpha030"
    Write-Host "  14b_mixed120k"
    Write-Host "  14c_mpc_cbf_seed31, 14c_mixed120k_seed31, 14c_top2_seed31, 14c_cbf_burden_seed31"
    Write-Host ""
    Write-Host "Example:"
    Write-Host "  .\experiments\run_mujoco_visual_suite.ps1 -Preset 14c_mixed120k_seed31"
    Write-Host "  .\experiments\run_mujoco_visual_suite.ps1 -Preset 14a_mixed120k_alpha030 -DryRun"
    exit 0
}

switch ($Preset) {
    "figure8_direct" {
        $FigureArgs = @("experiments\run_mushr_figure8_direct.py")
        if ($DryRun) {
            $FigureArgs += @("--dry-run")
        }
        else {
            $FigureArgs += @("--live")
        }
        Write-Host ""
        Write-Host "py $($FigureArgs -join ' ')" -ForegroundColor Cyan
        & py @FigureArgs
    }
    "mpc_circle" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--trajectory", "circle",
            "--scenario", "v2_lookahead_static",
            "--method", "mpc_only",
            "--no-randomization"
        )
    }
    "mpc_lane_change" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--trajectory", "lane_change",
            "--scenario", "v2_lookahead_static",
            "--method", "mpc_only",
            "--no-randomization"
        )
    }
    "v1_center_static" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "v1_center_static",
            "--method", "mpc_cbf",
            "--no-randomization"
        )
    }
    "v15_center_bias" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "v15_center_bias",
            "--method", "mpc_cbf",
            "--no-randomization"
        )
    }
    "v2_lookahead_static" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "v2_lookahead_static",
            "--method", "mpc_cbf",
            "--no-randomization"
        )
    }
    "v3_late_detection" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "v3_late_detection",
            "--method", "mpc_cbf",
            "--no-randomization"
        )
    }
    "14a_mpc_only" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14a",
            "--method", "mpc_only",
            "--seed", "17"
        )
    }
    "14a_mpc_cbf" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14a",
            "--method", "mpc_cbf",
            "--seed", "17"
        )
    }
    "14a_mixed120k_alpha020" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14a",
            "--method", "residual_sac_cbf",
            "--policy", "mixed120k",
            "--alpha", "0.20",
            "--seed", "17"
        )
    }
    "14a_mixed120k_alpha030" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14a",
            "--method", "residual_sac_cbf",
            "--policy", "mixed120k",
            "--alpha", "0.30",
            "--seed", "17"
        )
    }
    "14b_mixed120k" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14b",
            "--method", "residual_sac_cbf",
            "--policy", "mixed120k",
            "--alpha", "0.20",
            "--seed", "17"
        )
    }
    "14c_mpc_cbf_seed31" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14c",
            "--method", "mpc_cbf",
            "--seed", "31"
        )
    }
    "14c_mixed120k_seed31" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14c",
            "--method", "residual_sac_cbf",
            "--policy", "mixed120k",
            "--alpha", "0.20",
            "--seed", "31"
        )
    }
    "14c_top2_seed31" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14c",
            "--method", "residual_sac_cbf",
            "--policy", "top2",
            "--seed", "31"
        )
    }
    "14c_cbf_burden_seed31" {
        Invoke-LiveCommand @(
            "experiments\run_residual_mujoco_live.py",
            "--scenario", "14c",
            "--method", "residual_sac_cbf",
            "--policy", "cbf_burden",
            "--seed", "31"
        )
    }
}
