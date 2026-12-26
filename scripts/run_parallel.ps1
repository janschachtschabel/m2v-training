# Trains several models on two GPUs so both are busy the whole time:
#   1. `m2vtrain embed` computes the teacher embeddings of ALL configs in one pass, split across both GPUs
#      (teacher.devices). Texts the configs share are encoded once.
#   2. One queue per GPU (CUDA_VISIBLE_DEVICES=0 / 1) then trains the runs side by side; they read their targets
#      from the warm cache and only need the GPU for distillation, tokenlearn, pair training and evaluation.
#
# Usage (from the repository folder; start it detached through scripts\server.ps1 start-arctic):
#   .\scripts\run_parallel.ps1 -Gpu0 configs\arctic-edu\standard-512.json,configs\arctic-edu\small-256.json -Gpu1 configs\arctic-edu\max-1024.json
# The queues end early once runs\queue.stop exists (scripts\server.ps1 stop).
# -Gpu0 / -Gpu1 take comma-separated config lists (one string, so the script also works when started with -File).
param([string]$Gpu0 = "", [string]$Gpu1 = "", [switch]$SkipEmbed)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
function Split-List([string]$list) { @($list -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ }) }
$Gpu0List = Split-List $Gpu0
$Gpu1List = Split-List $Gpu1
$all = @($Gpu0List + $Gpu1List)
if ($all.Count -eq 0) { Write-Host "error: no configs given"; exit 2 }

if (-not $SkipEmbed) {
    Write-Host "$(Get-Date -Format s) embed $($all -join ' ') (both GPUs)"
    & $python -m m2vtrain embed @all
    if ($LASTEXITCODE -ne 0) { Write-Host "$(Get-Date -Format s) FAILED embed"; exit 1 }
}
if (Test-Path "runs\queue.stop") { Write-Host "$(Get-Date -Format s) stopped after embed"; exit 0 }

$queue = Join-Path $root "scripts\run_queue.ps1"
$jobs = @()
foreach ($pair in @(@("0", $Gpu0List), @("1", $Gpu1List))) {
    $gpu, $configs = $pair[0], @($pair[1])
    if ($configs.Count -eq 0) { continue }
    $env:CUDA_VISIBLE_DEVICES = $gpu  # inherited by the queue process started next
    $log = Join-Path $root "runs\queue-parallel-gpu$gpu.log"
    $arguments = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$queue`"") + $configs
    $jobs += Start-Process -FilePath "powershell" -ArgumentList $arguments -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    Write-Host "$(Get-Date -Format s) GPU $gpu queue (PID $($jobs[-1].Id)): $($configs -join ' ') -> $log"
}
Remove-Item Env:\CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$jobs | Wait-Process
Write-Host "$(Get-Date -Format s) all queues done"
