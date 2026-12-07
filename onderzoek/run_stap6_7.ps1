# Werker: draait na elkaar stap 7 (YOLO) en de resterende VGG-16-runs van stap 6, beide met --resume.
# Niet rechtstreeks starten maar via start_stap6_7.ps1 (dat zorgt dat het blijft draaien na het sluiten van SSH).
# Veilig om opnieuw te starten: afgeronde runs worden overgeslagen.

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force uitvoer | Out-Null
$log = Join-Path $PSScriptRoot 'uitvoer\daemon.log'
$status = Join-Path $PSScriptRoot 'uitvoer\daemon_status.txt'

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { $python = (Get-Command python).Source }

function Schrijf($tekst) { ('[{0}] {1}' -f (Get-Date -Format 'HH:mm:ss'), $tekst) | Out-File -FilePath $log -Append -Encoding utf8 }

# Voorkom dat Windows in slaapstand gaat zolang deze werker draait.
Add-Type -Namespace Win -Name Slaap -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[void][Win.Slaap]::SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
'bezig' | Set-Content $status
Schrijf "python: $python"

& $python -c "import torch, torchvision, ultralytics, cv2, PIL" 2>&1 | Out-File -FilePath $log -Append -Encoding utf8
if ($LASTEXITCODE -ne 0) {
    Schrijf 'FOUT: pakketten ontbreken. Draai eerst: pip install -r requirements.txt'
    'fout' | Set-Content $status
    exit 1
}

$taken = @(
    @{ naam = 'stap 7 (YOLO)';          args = @('train_stap7.py', '--resume') },
    @{ naam = 'stap 6 (VGG-16 verder)'; args = @('train_stap6.py', '--models', 'vgg16', '--resume') }
)
$fouten = @()
foreach ($taak in $taken) {
    Schrijf ("start " + $taak.naam)
    & $python -u @($taak.args) 2>&1 | Out-File -FilePath $log -Append -Encoding utf8
    if ($LASTEXITCODE -eq 0) { Schrijf ("klaar " + $taak.naam) } else { Schrijf ("FOUT bij " + $taak.naam); $fouten += $taak.naam }
}

if ($fouten.Count -eq 0) { 'klaar' | Set-Content $status } else { 'fout: ' + ($fouten -join ', ') | Set-Content $status }
Schrijf ('status: ' + (Get-Content $status))
