[CmdletBinding()]
param([int]$Seed = 42, [switch]$Apply)
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$arguments = @('-m', 'invoice_ocr', 'template', 'split', '--root', $projectRoot, '--seed', $Seed)
if ($Apply) { $arguments += '--apply' }
& python @arguments
if ($LASTEXITCODE -ne 0) { throw 'Template split failed; see the error above.' }
