# Interactive gesture recording session. Run in its own visible PowerShell window.
#   powershell -ExecutionPolicy Bypass -File gesture_kit\record_session.ps1 -Person naren
# Needs SSH_ASKPASS env vars (inherited from the window that launches it) and /tmp/amg_record on the Pi.
param([string]$Person = "naren", [int]$Cues = 20, [switch]$NoLiveView,
      [int]$CuePeriodMs = 4500)
# CuePeriodMs: time between GO cues (amg_record default is 3000ms). Raised to
# give more time per swipe and reduce rushed/incomplete gestures -- does not
# change the 1.6s training window extracted around each cue (train.py's
# PRE/POST are independent of this), just the rest time between cues.

# Force askpass regardless of whether the launching window's env already has
# it (it may not -- that's why ssh/scp sometimes prompted for a password
# interactively even though askpass.bat exists). This also ensures any
# Start-Process child (the live viewer) inherits it correctly.
$env:SSH_ASKPASS = "C:\Users\naren\askpass.bat"
$env:SSH_ASKPASS_REQUIRE = "force"

# The Pi regenerates its SSH host keys on every boot (its filesystem is
# read-only / RAM-backed), so the previous boot's known_hosts entry always
# mismatches after a reboot and otherwise disables password auth entirely.
# Bypass host-key storage outright -- /dev/null (not Windows "NUL") because
# the resolved ssh.exe here is Git's POSIX build, which needs the POSIX path.
$sshOpts = @("-o","StrictHostKeyChecking=no","-o","UserKnownHostsFile=/dev/null","-o","GlobalKnownHostsFile=/dev/null")

$ip   = "qnxuser@10.0.0.1"
$t    = Get-Date -Format HHmmss
$root = Split-Path $PSScriptRoot -Parent
$rec  = Join-Path $root "rec"
New-Item -ItemType Directory -Force -Path $rec | Out-Null
$pyExe = Join-Path $root ".venv\Scripts\python.exe"
$liveScript = Join-Path $PSScriptRoot "tools\live_follow.py"

function Start-LiveView($remoteFile) {
  if ($NoLiveView) { return $null }
  return Start-Process -FilePath $pyExe -ArgumentList @($liveScript, "--remote", "${ip}:/tmp/$remoteFile", "--interval", "0.3") -PassThru -WindowStyle Normal
}
function Invoke-Ssh([string[]]$rest) { & ssh @sshOpts @rest }
function Invoke-Scp([string[]]$rest) { & scp @sshOpts @rest }
function Stop-LiveView($proc) {
  if ($proc) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
}

$hint = @{
  swipe_left  = "one deliberate swipe (0.5-1 s) across the sensor on each GO"
  swipe_right = "one deliberate swipe (0.5-1 s) across the sensor on each GO"
  swipe_up    = "one deliberate swipe (0.5-1 s) across the sensor on each GO"
  swipe_down  = "one deliberate swipe (0.5-1 s) across the sensor on each GO"
  none        = "do NOT swipe. Vary per file: idle / hand resting / walk past / reach past / random wiggle"
}
$order = @("swipe_left","swipe_right","swipe_up","swipe_down","none","none","none","none")
$names = @()

$i = 0
foreach ($l in $order) {
  $i++
  $f = "${Person}_${l}_${t}_$i.amg"
  Write-Host ""
  Write-Host "[$i/$($order.Count)] $l : $($hint[$l])"
  Write-Host "Keep your hand OUT of view for the first 3 s. Same sensor position and orientation for every file."
  Read-Host "Press Enter to start"
  $live = Start-LiveView $f
  Start-Sleep -Milliseconds 400
  Invoke-Ssh @("-t", $ip, "/tmp/amg_record --out /tmp/$f --label $l --cue-count $Cues --cue-period-ms $CuePeriodMs")
  Stop-LiveView $live
  $names += $f
}

Write-Host ""
Write-Host "Empty scene, 60 s: nobody in front of the sensor."
Read-Host "Press Enter to start"
$fe = "${Person}_empty_$t.amg"
$live = Start-LiveView $fe
Start-Sleep -Milliseconds 400
Invoke-Ssh @("-t", $ip, "/tmp/amg_record --out /tmp/$fe --label empty --duration-s 60")
Stop-LiveView $live
$names += $fe

Write-Host ""
Write-Host "Copying files to $rec ..."
foreach ($n in $names) { Invoke-Scp @("${ip}:/tmp/$n", "$rec\") }
Write-Host "DONE. $($names.Count) files in $rec. Tell Claude Code: recorded"
Read-Host "Press Enter to close"
