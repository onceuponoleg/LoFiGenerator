param(
    [switch]$RebuildAssets,
    [switch]$WithVox,
    [switch]$LightInstaller,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

Write-Host "=== 1. Проверка иконки и звуковых ассетов ===" -ForegroundColor Cyan
if (-not (Test-Path "static\favicon.ico")) {
    if (Test-Path "tools\make_favicon.py") {
        Write-Host "Генерирую иконки приложения (tools\make_favicon.py)..." -ForegroundColor Yellow
        python tools\make_favicon.py
    } else {
        throw "Не найден static\favicon.ico — создайте иконку перед сборкой."
    }
}

if ($RebuildAssets -or -not (Test-Path "assets\drums\kick") -or -not (Test-Path "assets\instruments")) {
    Write-Host "Синтезирую автономную базу DSP v2 (542 семпла)..." -ForegroundColor Yellow
    if ($WithVox) {
        python tools\gen_synth_assets.py --force
    } else {
        python tools\gen_synth_assets.py --force --no-vox
    }
}

if (-not (Test-Path "assets\sys_voice") -and (Test-Path "tools\gen_sys_voice.py")) {
    Write-Host "Генерирую системные радио-уведомления (sys_voice)..." -ForegroundColor Yellow
    try {
        python tools\gen_sys_voice.py --lang en
    } catch {
        Write-Warning "Не удалось сгенерировать sys_voice (не критично): $_"
    }
}

if (-not $SkipTests) {
    Write-Host "=== 2. Проверка ядра автотестами (pytest) ===" -ForegroundColor Cyan
    python -m pytest
    if ($LASTEXITCODE -ne 0) {
        throw "Автотесты не прошли — сборка остановлена."
    }
}

Write-Host "=== 3. Сборка приложения через PyInstaller (--onedir) ===" -ForegroundColor Cyan
if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
if (Test-Path "dist\LoFiForge") { Remove-Item -Recurse -Force "dist\LoFiForge" }

python -m PyInstaller --noconfirm --clean installer\LoFiForge.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller завершился с ошибкой."
}

if (-not $LightInstaller) {
    Write-Host "=== 4. Копирование готовой библиотеки ассетов в сборку ===" -ForegroundColor Cyan
    Copy-Item -Recurse -Force "assets" "dist\LoFiForge\assets"
} else {
    Write-Host "=== 4. Режим LightInstaller: ассеты синтезируются при первом запуске ===" -ForegroundColor Yellow
}

Write-Host "=== 5. Компиляция Windows-установщика (Inno Setup 6) ===" -ForegroundColor Cyan
$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $Iscc) {
    Write-Warning "Inno Setup 6 не найден. Портативная версия уже готова: dist\LoFiForge\LoFiForge.exe"
    Write-Host "Установите Inno Setup 6 (winget install JRSoftware.InnoSetup) и запустите скрипт снова."
    exit 0
}

& $Iscc "installer\LoFiForge.iss"
if ($LASTEXITCODE -ne 0) {
    throw "Inno Setup завершился с ошибкой."
}

Write-Host "`nГотово! Установщик сохранён в папке release\" -ForegroundColor Green
