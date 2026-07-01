@echo off
setlocal

cd /d "%~dp0"

set "VENV_DIR=.venv"
set "REQUIREMENTS=requirements.txt"

if not exist "%REQUIREMENTS%" (
    echo ERRO: "%REQUIREMENTS%" nao foi encontrado em "%CD%".
    exit /b 1
)

set "PYTHON_CMD="
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PYTHON_CMD=py -3.12"
)

if not defined PYTHON_CMD (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3.11 -c "import sys" >nul 2>nul
        if not errorlevel 1 set "PYTHON_CMD=py -3.11"
    )
)

if not defined PYTHON_CMD (
    echo ERRO: Python 3.12 ou 3.11 nao foi encontrado.
    echo O projeto usa PyAudio, que nao possui wheel compativel com Python 3.14.
    echo Instale o Python 3.12 de 64 bits e execute este arquivo novamente.
    exit /b 1
)

echo Interpretador selecionado:
%PYTHON_CMD% --version
if errorlevel 1 (
    echo ERRO: o interpretador selecionado nao pode ser executado.
    exit /b 1
)

if exist "%VENV_DIR%\" (
    echo Removendo a venv existente para garantir uma instalacao limpa...
    rmdir /s /q "%VENV_DIR%"
    if exist "%VENV_DIR%\" (
        echo ERRO: nao foi possivel remover "%VENV_DIR%".
        echo Feche processos que estejam usando a venv e tente novamente.
        exit /b 1
    )
)

echo Criando a venv em "%CD%\%VENV_DIR%"...
%PYTHON_CMD% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo ERRO: falha ao criar a venv.
    exit /b 1
)

echo Atualizando pip, setuptools e wheel...
call "%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo ERRO: falha ao atualizar as ferramentas de instalacao.
    exit /b 1
)

echo Instalando as dependencias de "%REQUIREMENTS%"...
call "%VENV_DIR%\Scripts\python.exe" -m pip install -r "%REQUIREMENTS%"
if errorlevel 1 (
    echo ERRO: falha ao instalar as dependencias.
    echo A venv foi mantida para permitir diagnostico.
    exit /b 1
)

echo.
echo Venv criada e dependencias instaladas com sucesso.
echo Para ativar: call "%VENV_DIR%\Scripts\activate.bat"

endlocal
