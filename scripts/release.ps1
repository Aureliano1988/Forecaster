param(
    [Parameter(Mandatory = $true)][string]$Version,
    [Parameter(Mandatory = $true)][string]$NotesFile,
    [string]$OutputRoot = (Join-Path $PSScriptRoot "..\releases"),
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
& $Python (Join-Path $PSScriptRoot "build_release.py") --version $Version --notes-file $NotesFile --output-root $OutputRoot
exit $LASTEXITCODE
