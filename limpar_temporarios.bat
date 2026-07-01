@echo off
setlocal

cd /d "%~dp0"

echo.
echo Este script vai apagar somente artefatos temporarios do Python:
echo - .venv
echo - .model_cache e .source_index
echo - __pycache__, *.pyc e *.pyo
echo - caches de testes, lint, cobertura e build
echo - log.txt
echo.
echo Serao preservados explicitamente:
echo - .env
echo - data, resultados, historico e recordings
echo - log_local_audio_gemini.txt
echo.
set /p "CONFIRM=Digite LIMPAR para continuar: "

if /i not "%CONFIRM%"=="LIMPAR" (
    echo Limpeza cancelada.
    exit /b 1
)

for %%D in (
    ".venv"
    ".model_cache"
    ".source_index"
    ".pytest_cache"
    ".mypy_cache"
    ".ruff_cache"
    ".tox"
    ".nox"
    "htmlcov"
    "build"
    "dist"
) do (
    if exist "%%~D\" (
        echo Removendo %%~D...
        rmdir /s /q "%%~D"
    )
)

for /d /r %%D in (__pycache__) do (
    if exist "%%~fD\" rmdir /s /q "%%~fD"
)

for /d %%D in (*.egg-info) do (
    if exist "%%~fD\" rmdir /s /q "%%~fD"
)

for /r %%F in (*.pyc) do del /f /q "%%~fF" 2>nul
for /r %%F in (*.pyo) do del /f /q "%%~fF" 2>nul

for %%F in (".coverage" "coverage.xml" "pip-log.txt" "log.txt") do (
    if exist "%%~F" del /f /q "%%~F" 2>nul
)

echo.
echo Limpeza concluida.
echo O arquivo .env e os dados locais foram preservados.

endlocal
