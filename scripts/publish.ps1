param(
    [string]$Repository = 'energyhub-surrogate',
    [switch]$Public
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    throw 'GitHub CLI is required. Install from https://cli.github.com/ and run gh auth login.'
}
gh auth status
if ($LASTEXITCODE -ne 0) { throw 'Run gh auth login before publishing.' }
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot '.git'))) {
    throw 'Initialize and commit this project before publishing.'
}
$existingOrigin = git remote get-url origin 2>$null
if ($LASTEXITCODE -eq 0) {
    throw "An origin already exists ($existingOrigin). Review it before pushing."
}
$visibility = if ($Public) { '--public' } else { '--private' }
gh repo create $Repository $visibility --source . --remote origin --push --description 'Self-supervised physics-aware surrogates for multi-energy dispatch optimization'
if ($LASTEXITCODE -ne 0) { throw 'Repository creation or push failed; inspect GitHub and origin before retrying.' }
