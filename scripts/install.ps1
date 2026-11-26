param(
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Forecaster"),
    [switch]$Launch,
    [string]$ProjectPath = "",
    [switch]$NoShortcuts,
    [string]$ShortcutRoot = "",
    [ValidateRange(0, 600)][int]$LockTimeoutSeconds = 60
)
$ErrorActionPreference = "Stop"

function Assert-PlainDirectory([string]$Directory) {
    $cursor = [IO.Path]::GetFullPath($Directory)
    while ($cursor) {
        if ((Test-Path -LiteralPath $cursor) -and
            ((Get-Item -LiteralPath $cursor -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Installation through junctions/symlinks is not supported: $cursor"
        }
        $parent = Split-Path -Parent $cursor
        if ($parent -eq $cursor) { break }
        $cursor = $parent
    }
}

function Assert-Payload([string]$Path, $Manifest) {
    $item = Get-Item -LiteralPath $Path
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked payload is not supported" }
    if ($item.Length -ne $Manifest.size) { throw "Payload size mismatch" }
    if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Manifest.sha256) {
        throw "Payload checksum mismatch"
    }
    $fileVersion = [Diagnostics.FileVersionInfo]::GetVersionInfo($Path).ProductVersion
    if ($fileVersion -ne $Manifest.version) { throw "EXE product version mismatch" }
}

$mutex = $null
$held = $false
$incoming = $null
$backup = $null
$replaced = $false
$succeeded = $false
try {
    $InstallDir = [IO.Path]::GetFullPath($InstallDir)
    Assert-PlainDirectory $InstallDir
    if ($ProjectPath -match '["\r\n]') { throw "Invalid project path" }
    $manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot "release.json") -Raw -Encoding UTF8 | ConvertFrom-Json
    $architecture = [Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString().ToLowerInvariant().Replace("x64", "amd64")
    if ($manifest.version -notmatch '^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$' -or
        $manifest.executable -ne "Forecaster.exe" -or $manifest.platform -ne "windows" -or
        $manifest.architecture -ne $architecture -or
        $manifest.sha256 -notmatch '^[a-f0-9]{64}$') { throw "Invalid or incompatible release manifest" }
    $source = Join-Path $PSScriptRoot "Forecaster.exe"
    Assert-Payload $source $manifest
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        $mutexKey = [BitConverter]::ToString($hasher.ComputeHash([Text.Encoding]::UTF8.GetBytes($InstallDir.ToLowerInvariant()))).Replace("-", "")
    } finally { $hasher.Dispose() }
    $mutex = New-Object Threading.Mutex($false, "Local\ForecasterInstall-$mutexKey")
    try { $held = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $held = $true }
    if (-not $held) { throw "Another installation is in progress" }
    $target = Join-Path $InstallDir "Forecaster.exe"
    Assert-PlainDirectory $target
    if (Test-Path -LiteralPath $target) {
        $oldVersion = [Diagnostics.FileVersionInfo]::GetVersionInfo($target).ProductVersion
        if ($oldVersion -and [version]$oldVersion -gt [version]$manifest.version) { throw "Downgrade refused" }
    }
    $incoming = Join-Path $InstallDir ("Forecaster-" + [guid]::NewGuid().ToString("N") + ".new")
    $backup = Join-Path $InstallDir ("Forecaster-" + [guid]::NewGuid().ToString("N") + ".bak")
    Copy-Item -LiteralPath $source -Destination $incoming
    Assert-Payload $incoming $manifest
    # A running PyInstaller EXE may stay locked after its Python child exits.
    $deadline = [DateTime]::UtcNow.AddSeconds($LockTimeoutSeconds)
    while (Test-Path -LiteralPath $target) {
        try {
            $stream = [IO.File]::Open($target, "Open", "ReadWrite", "None")
            $stream.Dispose()
            Move-Item -LiteralPath $target -Destination $backup
            break
        } catch {
            if ([DateTime]::UtcNow -ge $deadline) { throw "Close all Forecaster instances and retry. $($_.Exception.Message)" }
            Start-Sleep -Milliseconds 500
        }
    }
    Move-Item -LiteralPath $incoming -Destination $target
    $replaced = $true
    Assert-Payload $target $manifest
    if (-not $NoShortcuts) {
        if ($ShortcutRoot) {
            $desktop = Join-Path $ShortcutRoot "Desktop"
            $programs = Join-Path $ShortcutRoot "Programs"
        } else {
            $desktop = [Environment]::GetFolderPath("DesktopDirectory")
            $programs = [Environment]::GetFolderPath("Programs")
        }
        $shell = New-Object -ComObject WScript.Shell
        try {
            foreach ($directory in @($desktop, (Join-Path $programs "Forecaster"))) {
                New-Item -ItemType Directory -Force -Path $directory | Out-Null
                $shortcutPath = Join-Path $directory "Forecaster.lnk"
                $shortcut = $shell.CreateShortcut($shortcutPath)
                $shortcut.TargetPath = $target
                $shortcut.Arguments = ""
                $shortcut.WorkingDirectory = $InstallDir
                $shortcut.IconLocation = "$target,0"
                $shortcut.Description = "Displacement Forecaster $($manifest.version)"
                $shortcut.Save()
                $savedShortcut = $shell.CreateShortcut($shortcutPath)
                try {
                    if ($savedShortcut.TargetPath -ne $target -or $savedShortcut.Arguments -ne "" -or
                        $savedShortcut.WorkingDirectory -ne $InstallDir -or $savedShortcut.IconLocation -ne "$target,0") {
                        throw "Shortcut verification failed: $shortcutPath"
                    }
                } finally { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($savedShortcut) }
                [void][Runtime.InteropServices.Marshal]::ReleaseComObject($shortcut)
            }
        } finally { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($shell) }
        # Refresh these two links without clearing the user's global icon cache.
        try {
            if (-not ("Forecaster.ShellNotify" -as [type])) {
                Add-Type -Namespace Forecaster -Name ShellNotify -MemberDefinition @"
                [System.Runtime.InteropServices.DllImport("shell32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
                public static extern void SHChangeNotify(uint eventId, uint flags, string item, System.IntPtr unused);
"@
            }
            foreach ($path in @((Join-Path $desktop "Forecaster.lnk"), (Join-Path $programs "Forecaster\Forecaster.lnk"))) {
                [Forecaster.ShellNotify]::SHChangeNotify(0x2000, 0x0005, $path, [IntPtr]::Zero)
            }
        } catch {
            Write-Warning "Shortcuts were updated, but Explorer could not be notified: $($_.Exception.Message)"
        }
    }
    $succeeded = $true
    if (Test-Path -LiteralPath $backup) { Remove-Item -LiteralPath $backup }
    Write-Host "Forecaster $($manifest.version) installed to $InstallDir"
    if ($Launch) {
        if ($ProjectPath) {
            Start-Process -FilePath $target -WorkingDirectory $InstallDir -ArgumentList ('--project "' + $ProjectPath + '"')
        } else {
            Start-Process -FilePath $target -WorkingDirectory $InstallDir
        }
    }
} catch {
    if (-not $succeeded) {
        if ($replaced -and (Test-Path -LiteralPath $target)) { Remove-Item -LiteralPath $target }
        if ($backup -and (Test-Path -LiteralPath $backup)) { Move-Item -LiteralPath $backup -Destination $target }
    }
    throw
} finally {
    if ($incoming -and (Test-Path -LiteralPath $incoming)) { Remove-Item -LiteralPath $incoming }
    if ($held) { $mutex.ReleaseMutex() }
    if ($mutex) { $mutex.Dispose() }
}
