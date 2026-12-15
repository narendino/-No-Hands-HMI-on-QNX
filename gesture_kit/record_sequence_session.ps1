# Records a real back-to-back gesture SEQUENCE in one file (via amg_record's
# --sequence), instead of N repeats of one gesture. Captures genuine
# transition/retraction motion between two different real swipes -- the
# training data category missing from every earlier session, and the likely
# cause of live false triggers (see RESULTS.md's live-deployment findings).
#   powershell -ExecutionPolicy Bypass -File gesture_kit\record_sequence_session.ps1 -Person naren
param([string]$Person = "naren", [int]$CuePeriodMs = 4500, [switch]$NoLiveView)

$env:SSH_ASKPASS = "C:\Users\naren\askpass.bat"
$env:SSH_ASKPASS_REQUIRE = "force"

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

# Covers left<->right and up<->down, both directions, several times each.
# Every consecutive pair in this list becomes one transition-window
# candidate in train.py's load_windows() (labeled "none"), on top of the 8
# correctly-labeled real swipe windows.
$sequence = "swipe_left,swipe_right,swipe_left,swipe_right,swipe_up,swipe_down,swipe_up,swipe_down," +
            "swipe_right,swipe_left,swipe_right,swipe_left,swipe_down,swipe_up,swipe_down,swipe_up"
$seqList = $sequence -split ","

Write-Host ""
Write-Host "SEQUENCE recording: $($seqList.Count) cues, in this exact order:"
for ($i = 0; $i -lt $seqList.Count; $i++) { Write-Host "  $($i+1). $($seqList[$i])" }
Write-Host ""
Write-Host "IMPORTANT: do NOT return to full rest between cues like in a normal"
Write-Host "session -- reposition/retract your hand quickly and naturally for the"
Write-Host "next swipe, the way you actually would in continuous use. Keep your"
Write-Host "hand OUT of view only for the first 3s (background capture)."
Read-Host "Press Enter to start"

$f = "${Person}_sequence_${t}_1.amg"
$live = Start-LiveView $f
Start-Sleep -Milliseconds 400
Invoke-Ssh @("-t", $ip, "/tmp/amg_record --out /tmp/$f --sequence $sequence --cue-period-ms $CuePeriodMs")
Stop-LiveView $live

Write-Host ""
Write-Host "Copying file to $rec ..."
Invoke-Scp @("${ip}:/tmp/$f", "$rec\")
Write-Host "DONE. 1 file in $rec. Tell Claude Code: recorded sequence"
Read-Host "Press Enter to close"
