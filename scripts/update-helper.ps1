param(
    [Parameter(Mandatory = $true)][string]$Handoff,
    [ValidateRange(1, 600)][int]$ApprovalTimeoutSeconds = 120,
    [ValidateRange(1, 600)][int]$ExitTimeoutSeconds = 120,
    [switch]$NoErrorDialog,
    [switch]$NoSuccessDialog
)
$ErrorActionPreference = "Stop"
$logRoot = Join-Path $env:LOCALAPPDATA "Forecaster"
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$log = Join-Path $logRoot "update.log"
$success = $false
try {
    if ([IO.Path]::GetFullPath((Split-Path -Parent $Handoff)) -ne $PSScriptRoot) { throw "Invalid handoff location" }
    $request = Get-Content -LiteralPath $Handoff -Raw -Encoding UTF8 | ConvertFrom-Json
    $process = [Diagnostics.Process]::GetProcessById([int]$request.pid)
    # Acquire the process handle before declaring readiness (prevents PID reuse).
    $null = $process.Handle
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot "ready"), "ready")
    $deadline = [DateTime]::UtcNow.AddSeconds($ApprovalTimeoutSeconds)
    while (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot "commit"))) {
        if ($process.HasExited -or [DateTime]::UtcNow -ge $deadline) { throw "Update shutdown was not approved" }
        Start-Sleep -Milliseconds 100
    }
    if (-not $process.WaitForExit($ExitTimeoutSeconds * 1000)) { throw "Forecaster did not exit; update cancelled" }
    $arguments = @{
        InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Forecaster")
    }
    & (Join-Path $PSScriptRoot "install.ps1") @arguments *>&1 | Out-File -LiteralPath $log -Encoding UTF8
    if (-not $?) { throw "Installation failed. See $log" }
    $success = $true
} catch {
    ($_ | Out-String) | Out-File -LiteralPath $log -Append -Encoding UTF8
    if (-not $NoErrorDialog) {
        $popup = New-Object -ComObject WScript.Shell
        [void]$popup.Popup("Forecaster update failed. The previous installation is retained.`nLog: $log", 0, "Forecaster", 16)
    }
} finally {
    if ($process) { $process.Dispose() }
    if ($success) {
        # Remove only this updater's uniquely created local staging directory.
        $expected = [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA "Forecaster\Updates"))
        if ((Split-Path -Parent $PSScriptRoot) -eq $expected -and (Split-Path -Leaf $PSScriptRoot) -like "update-*") {
            try {
                Remove-Item -LiteralPath $PSScriptRoot -Recurse -Force
            } catch {
                # Cleanup trouble must not turn a completed installation into a failure.
                ($_ | Out-String) | Out-File -LiteralPath $log -Append -Encoding UTF8
            }
        }
    }
}
if (-not $success) { exit 1 }
# Deliberately ignore legacy restart/project fields. Never launch the EXE here.
$message = if ($request.success_message) { [string]$request.success_message } else {
    "An app is updated.`n`nDesktop and Start menu shortcuts have been updated.`nOpen Forecaster from either shortcut."
}
$message | Out-File -LiteralPath $log -Append -Encoding UTF8
if (-not $NoSuccessDialog) {
    $popup = New-Object -ComObject WScript.Shell
    try {
        [void]$popup.Popup($message, 0, "Forecaster", 64)
    } finally { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($popup) }
}
