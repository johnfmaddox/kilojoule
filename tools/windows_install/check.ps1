# Installs MiKTeX and kiloJoule on a clean Windows and exports a notebook, noting how each step went.
#
# tools/test_windows_install.py starts it inside Windows Sandbox and says what it does. It installs programs,
# so it stops if it isn't in a sandbox. Written for Windows PowerShell 5.1, the one a new Windows has, which
# reads this file as ASCII.

param(
    [string]$Kit = 'C:\kit',
    [string]$Results = 'C:\results',
    [string]$Work = (Join-Path $HOME 'kj-notebooks'),
    [switch]$OutsideSandbox
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

if ($env:USERNAME -ne 'WDAGUtilityAccount' -and -not $OutsideSandbox) {
    throw 'This installs programs, and is for Windows Sandbox: python tools/test_windows_install.py'
}

$script:Done = @()
New-Item -ItemType Directory -Force $Work, $Results | Out-Null

function Update-Path {
    # what a new terminal would have
    $env:Path = @('Machine', 'User' | ForEach-Object { [Environment]::GetEnvironmentVariable('Path', $_) }) -join ';'
}

function Get-WindowTitles {
    if ($OutsideSandbox) { return }  # whoever's computer it is has windows of their own
    Get-Process | Where-Object MainWindowTitle | ForEach-Object MainWindowTitle
}

function Save-Screen([string]$File) {
    if ($OutsideSandbox) { return }
    try {
        Add-Type -AssemblyName System.Windows.Forms, System.Drawing
        $area = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
        $picture = New-Object System.Drawing.Bitmap $area.Width, $area.Height
        [System.Drawing.Graphics]::FromImage($picture).CopyFromScreen($area.Location, [System.Drawing.Point]::Empty, $area.Size)
        $picture.Save($File)
    } catch { Write-Host "No picture of the screen: $_" }
}

function Write-Summary {
    $lines = $script:Done | ForEach-Object { '{0,-8} {1,6:0} s  {2}' -f $_.result, $_.seconds, $_.name }
    if ($Steps.skipped) { $lines = @("Left out: MiKTeX step $($Steps.skipped -join ', ')") + $lines }
    $lines | Set-Content -Encoding UTF8 (Join-Path $Results 'summary.txt')
    ConvertTo-Json @($script:Done) | Set-Content -Encoding UTF8 (Join-Path $Results 'summary.json')
}

# Run a command in a PowerShell of its own, and keep what it printed. One that runs past its time is stopped.
# A step that later ones need is -Needed: they aren't tried without it.
function Invoke-Step([string]$Name, [string]$Command, [int]$Minutes = 20, [switch]$Needed) {
    $file = Join-Path $Results ('{0:00} {1}' -f ($script:Done.Count + 1), $Name)
    Write-Host "`n$Name" -ForegroundColor Cyan
    Write-Host "> $Command"
    Update-Path
    $text = @"
`$ErrorActionPreference = 'Stop'
`$ProgressPreference = 'SilentlyContinue'
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding `$false } catch {}
Set-Location -LiteralPath '$Work'
try {
$Command
} catch { [Console]::Error.WriteLine("`$_"); exit 1 }
if (`$null -ne `$LASTEXITCODE) { exit `$LASTEXITCODE }
"@
    $open = @(Get-WindowTitles)
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($text))
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $process = Start-Process powershell.exe -PassThru -NoNewWindow `
        -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-OutputFormat', 'Text', '-EncodedCommand', $encoded `
        -RedirectStandardOutput "$file.txt" -RedirectStandardError "$file.errors.txt"
    $null = $process.Handle  # without this, Windows PowerShell loses the exit code
    $asked = @()
    while (-not $process.WaitForExit(5000) -and $clock.Elapsed.TotalMinutes -lt $Minutes) {
        # a window that opens may be a question that the step is waiting on
        foreach ($title in @(Get-WindowTitles)) {
            if ($open -notcontains $title -and $asked -notcontains $title) {
                $asked += $title
                Write-Host "A window is open: $title" -ForegroundColor Yellow
                Save-Screen "$file window $($asked.Count).png"
            }
        }
    }
    $result = 'ok'
    if (-not $process.HasExited) {
        $result = 'TOO LONG'
        Save-Screen "$file.png"
        taskkill.exe /PID $process.Id /T /F | Out-Null
    } elseif ($process.ExitCode -ne 0) {
        $result = "FAILED"
    }
    $script:Done += [pscustomobject]@{
        name = $Name; command = $Command; result = $result; seconds = [math]::Round($clock.Elapsed.TotalSeconds, 1)
        exit = $(if ($process.HasExited) { $process.ExitCode }); windows = $asked
    }
    Write-Summary
    foreach ($printed in "$file.txt", "$file.errors.txt") {
        if ((Test-Path $printed) -and -not (Get-Item $printed).Length) { Remove-Item $printed; continue }
        Get-Content -Encoding UTF8 $printed -Tail 8 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
    }
    Write-Host ('{0}, {1:0} s' -f $result, $clock.Elapsed.TotalSeconds) -ForegroundColor $(if ($result -eq 'ok') { 'Green' } else { 'Red' })
    if ($Needed -and $result -ne 'ok') { throw "Stopped: the rest needs '$Name'. What it printed is in $Results" }
}

function Get-MiktexPackages {
    # one line a package, with whether it's installed: compared before and after the export
    Update-Path
    if (Get-Command miktex -ErrorAction SilentlyContinue) { & miktex packages list --template '{id} {isInstalled}' }
}

$Steps = Get-Content -Raw -Encoding UTF8 (Join-Path $Kit 'steps.json') | ConvertFrom-Json

try {
    Update-Path
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        # https://learn.microsoft.com/windows/package-manager/winget/#install-winget-on-windows-sandbox
        Invoke-Step 'winget, which Windows has and the sandbox lacks' -Needed @'
Install-PackageProvider -Name NuGet -Force | Out-Null
Install-Module -Name Microsoft.WinGet.Client -Force -Repository PSGallery | Out-Null
Repair-WinGetPackageManager -AllUsers
'@
    }

    foreach ($step in $Steps.miktex) { Invoke-Step "MiKTeX step $($step.step)" $step.command }
    Invoke-Step 'LaTeX is found' 'xelatex --version' -Needed
    if (Get-Command initexmf -ErrorAction SilentlyContinue) { Invoke-Step 'MiKTeX report' 'initexmf --report' }

    Invoke-Step 'uv' $Steps.uv -Needed
    Invoke-Step 'kiloJoule' -Needed "uv init --bare --python 3.14`nuv add '$($Steps.package)' jupyterlab pypandoc-binary"
    Copy-Item (Join-Path $Kit 'sample.ipynb') $Work
    Invoke-Step 'Run the notebook' 'uv run jupyter nbconvert --to notebook --execute --inplace sample.ipynb' -Needed

    $before = @(Get-MiktexPackages)
    Invoke-Step 'First PDF' "uv run python '$Kit\export.py' sample.ipynb '$Results\First.pdf'" -Minutes 30
    $after = @(Get-MiktexPackages)
    if ($before -and $after) {
        Compare-Object $before $after | Where-Object SideIndicator -eq '=>' | ForEach-Object { ($_.InputObject -split ' ')[0] } |
            Set-Content -Encoding UTF8 (Join-Path $Results 'packages downloaded for the first PDF.txt')
    }
    Invoke-Step 'Second PDF' "uv run python '$Kit\export.py' sample.ipynb '$Results\Second.pdf'"
} catch {
    Write-Host "`n$_" -ForegroundColor Red
} finally {
    Copy-Item (Join-Path $Work 'sample.ipynb') $Results -ErrorAction SilentlyContinue
    foreach ($root in $env:LOCALAPPDATA, $env:ProgramData) {
        $logs = Join-Path $root 'MiKTeX'
        if (-not $OutsideSandbox -and (Test-Path $logs)) {
            $to = New-Item -ItemType Directory -Force (Join-Path $Results "MiKTeX logs\$(Split-Path -Leaf $root)")
            Get-ChildItem $logs -Recurse -Filter *.log -ErrorAction SilentlyContinue | Copy-Item -Destination $to -ErrorAction SilentlyContinue
        }
    }
    Write-Host "`nSummary" -ForegroundColor Cyan
    Get-Content (Join-Path $Results 'summary.txt') -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
    Write-Host "`nThe results are in $Results, which is a folder on your own computer. Closing the sandbox deletes everything else."
}
