# Werker voor stap 5: draait de twee notebooks na elkaar en schrijft de voortgang weg.
# Niet rechtstreeks starten maar via start_stap5.ps1 (dat zorgt dat het blijft draaien na het sluiten van SSH).

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force uitvoer | Out-Null
$log = Join-Path $PSScriptRoot 'uitvoer\stap5.log'
$status = Join-Path $PSScriptRoot 'uitvoer\status.txt'

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { $python = (Get-Command python).Source }

function Schrijf($tekst) { ('[{0}] {1}' -f (Get-Date -Format 'HH:mm:ss'), $tekst) | Out-File -FilePath $log -Append -Encoding utf8 }

Remove-Item $log -ErrorAction SilentlyContinue
'bezig' | Set-Content $status
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUNBUFFERED = '1'
Schrijf "python: $python"

try {
    & $python -c "import torch, torchvision, cv2, matplotlib, nbclient, nbformat, ipykernel" 2>&1 | Out-File -FilePath $log -Append -Encoding utf8
    if ($LASTEXITCODE -ne 0) {
        Schrijf 'FOUT: pakketten ontbreken. Draai eerst: pip install -r requirements.txt'
        'fout' | Set-Content $status
        exit 1
    }
    Schrijf 'pakketten in orde'

    & $python -u run_notebooks.py 05a_achtergrondvarianten 05b_baseline 2>&1 | Out-File -FilePath $log -Append -Encoding utf8
    if ($LASTEXITCODE -eq 0) { 'klaar' | Set-Content $status } else { 'fout' | Set-Content $status }
} catch {
    Schrijf ('FOUT: ' + $_)
    'fout' | Set-Content $status
}
Schrijf ('status: ' + (Get-Content $status))
