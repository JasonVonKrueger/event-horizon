@echo off
rem Starts Event Horizon. Set BLENDER to a blender.exe path to choose a specific version.
setlocal
if not defined BLENDER for /d %%D in ("%ProgramFiles%\Blender Foundation\Blender *") do if exist "%%D\blender.exe" set "BLENDER=%%D\blender.exe"
if not defined BLENDER (
  echo Blender was not found. Install Blender 5.3 or newer, or set BLENDER to its path.
  pause
  exit /b 1
)
start "" "%BLENDER%" "%~dp0EventHorizon.blend" --python "%~dp0scripts\main.py"
