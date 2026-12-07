# Start stap 7 (YOLO) en de rest van stap 6 (VGG-16) los van deze PowerShell-sessie.
# Het blijft draaien als je SSH sluit of de verbinding wegvalt.
#   powershell -ExecutionPolicy Bypass -File start_stap6_7.ps1
# Voortgang:  Get-Content uitvoer\daemon_status.txt ; Get-Content uitvoer\stap7.log -Tail 5 ; Get-Content uitvoer\stap6.log -Tail 5

$worker = Join-Path $PSScriptRoot 'run_stap6_7.ps1'
$status = Join-Path $PSScriptRoot 'uitvoer\daemon_status.txt'

$bezig = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_stap6_7\.ps1' -and $_.CommandLine -notmatch 'Get-CimInstance' }
if ($bezig) {
    Write-Host "De werker draait al (proces $($bezig.ProcessId -join ', ')). Niets gestart."
    exit 1
}

$resultaat = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine      = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$worker`""
    CurrentDirectory = $PSScriptRoot
}
if ($resultaat.ReturnValue -eq 0) {
    Write-Host "Gestart (proces $($resultaat.ProcessId)). Volg de voortgang met:"
    Write-Host "  Get-Content `"$PSScriptRoot\uitvoer\daemon_status.txt`""
    Write-Host "  Get-Content `"$PSScriptRoot\uitvoer\stap7.log`" -Tail 5"
    Write-Host "  Get-Content `"$PSScriptRoot\uitvoer\stap6.log`" -Tail 5"
} else {
    Write-Host "Starten mislukt (code $($resultaat.ReturnValue))."
    exit 1
}
