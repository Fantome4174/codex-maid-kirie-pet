$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = 'python'
$Venv = Join-Path $Project '.venv'
if (-not (Test-Path (Join-Path $Venv 'Scripts\python.exe'))) { & $Python -m venv $Venv }
$VenvPython = Join-Path $Venv 'Scripts\python.exe'
& $VenvPython -m pip install --disable-pip-version-check -r (Join-Path $Project 'requirements.txt')
Push-Location $Project
try {
    & $VenvPython -m unittest discover -s tests -v
    & $VenvPython -m PyInstaller --noconfirm --clean --onefile --windowed `
        --runtime-tmpdir 'D:\CodexPetTemp' `
        --name MaidKiriePet --icon assets\pet.ico `
        --add-data 'assets\maid-kirie.webp;assets' app.py
}
finally { Pop-Location }
