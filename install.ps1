<#
.SYNOPSIS
  envman installer for Windows (PowerShell 5.1+ or PowerShell 7).
.EXAMPLE
  irm https://raw.githubusercontent.com/zch0726is-cmyk/Justin/main/install.ps1 | iex
.EXAMPLE
  .\install.ps1 -NoAI -NoHook          # from a checkout: installs that checkout
.NOTES
  Installs into its own virtualenv under %LOCALAPPDATA%\envman and puts envman.exe
  on your user PATH. Nothing needs Administrator rights.
#>
param(
    [switch]$NoAI,
    [switch]$NoHook,
    [switch]$InstallPython,   # install Python 3.13 with winget if it is missing
    [string]$Source = ""
)
$ErrorActionPreference = "Stop"

function Find-Python {
    foreach ($cand in @(@("py", "-3"), @("python"), @("python3"))) {
        $cmd = Get-Command $cand[0] -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $cmd -or $cmd.Source -like "*WindowsApps*") { continue }   # skip the Store alias stub
        $extra = @($cand | Select-Object -Skip 1)
        & $cmd.Source @extra -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>$null
        if ($LASTEXITCODE -eq 0) { return , (@($cmd.Source) + $extra) }
    }
    return $null
}

if (-not $Source) {
    if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot "pyproject.toml"))) { $Source = $PSScriptRoot }
    else { $Source = "git+https://github.com/zch0726is-cmyk/Justin" }
}

$py = Find-Python
if (-not $py) {
    if ($InstallPython) {
        winget install --id Python.Python.3.13 --exact --accept-source-agreements --accept-package-agreements
        $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
        $py = Find-Python
    }
    if (-not $py) {
        Write-Error "envman needs Python 3.11+. Install it (winget install Python.Python.3.13) or rerun with -InstallPython."
    }
}

$root = Join-Path $env:LOCALAPPDATA "envman"
$venv = Join-Path $root "venv"
$bin = Join-Path $root "bin"
Write-Host "Using $($py -join ' ')"
$pyExe = $py[0]; $pyArgs = @($py | Select-Object -Skip 1)
& $pyExe @pyArgs -m venv $venv
if ($LASTEXITCODE -ne 0) { throw "Python virtual environment creation failed" }
$vpy = Join-Path $venv "Scripts\python.exe"
& $vpy -m pip install --quiet --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
if ($Source -like "git+*") { $pkg = if ($NoAI) { "envman @ $Source" } else { "envman[ai] @ $Source" } }
else { $pkg = if ($NoAI) { $Source } else { "$Source[ai]" } }
& $vpy -m pip install --quiet --upgrade $pkg
if ($LASTEXITCODE -ne 0) { Write-Error "pip install failed" }

# Copy the launcher (it embeds the venv interpreter path), so only envman.exe lands on PATH.
New-Item -ItemType Directory -Force -Path $bin | Out-Null
Copy-Item (Join-Path $venv "Scripts\envman.exe") (Join-Path $bin "envman.exe") -Force
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (($userPath -split ";") -notcontains $bin) {
    [Environment]::SetEnvironmentVariable("Path", (($userPath.TrimEnd(";") + ";" + $bin).TrimStart(";")), "User")
    Write-Host "Added $bin to your user PATH."
}
$env:Path = "$bin;$env:Path"
Write-Host "Installed: $(Join-Path $bin 'envman.exe')"

if (-not $NoHook) {
    $profilePath = $PROFILE.CurrentUserAllHosts
    New-Item -ItemType Directory -Force -Path (Split-Path $profilePath) | Out-Null
    if (-not (Test-Path $profilePath) -or -not (Select-String -Path $profilePath -Pattern "envman init" -Quiet)) {
        Add-Content -Path $profilePath -Value "`n# envman shell integration`nenvman init powershell | Out-String | Invoke-Expression"
        Write-Host "Added shell integration to $profilePath (open a new terminal)."
    }
    $policy = Get-ExecutionPolicy -Scope CurrentUser
    if ($policy -in @("Restricted", "Undefined") -and (Get-ExecutionPolicy) -eq "Restricted") {
        Write-Warning "PowerShell won't load your profile under the 'Restricted' execution policy. To allow it:"
        Write-Warning "  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned"
    }
}

& (Join-Path $bin "envman.exe") doctor
