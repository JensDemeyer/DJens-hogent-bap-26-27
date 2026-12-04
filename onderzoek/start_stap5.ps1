# Start stap 5 (varianten maken + baseline trainen) los van deze PowerShell-sessie.
# Het blijft draaien als je SSH sluit of de verbinding wegvalt.
#   powershell -ExecutionPolicy Bypass -File start_stap5.ps1
# Voortgang:  Get-Content uitvoer\status.txt ; Get-Content uitvoer\stap5.log -Tail 20

$worker = Join-Path $PSScriptRoot 'run_stap5.ps1'
$status = Join-Path $PSScriptRoot 'uitvoer\status.txt'
if ((Test-Path $status) -and ((Get-Content $status) -eq 'bezig')) {
    Write-Host "Er lijkt al een run bezig (uitvoer\status.txt = bezig). Controleer eerst uitvoer\stap5.log."
    exit 1
}

$resultaat = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine      = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$worker`""
    CurrentDirectory = $PSScriptRoot
}
if ($resultaat.ReturnValue -eq 0) {
    Write-Host "Gestart (proces $($resultaat.ProcessId)). Volg de voortgang met:"
    Write-Host "  Get-Content `"$PSScriptRoot\uitvoer\status.txt`""
    Write-Host "  Get-Content `"$PSScriptRoot\uitvoer\stap5.log`" -Tail 20"
} else {
    Write-Host "Starten mislukt (code $($resultaat.ReturnValue))."
    exit 1
}
