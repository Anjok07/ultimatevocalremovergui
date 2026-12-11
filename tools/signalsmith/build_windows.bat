@echo off
rem Builds signalsmith_stretch.exe (UVR's Signalsmith engine) with Visual Studio 2022 and puts it in
rem the root of the tree, beside rubberband.exe. The C runtime is linked in (/MT): the exe needs no
rem Visual C++ redistributable.
setlocal
set "HERE=%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" > nul
if errorlevel 1 (echo Visual Studio 2022 was not found & exit /b 1)
cd /d "%HERE%"
cl /nologo /std:c++17 /O2 /MT /EHsc /I src /I src\linear\include signalsmith_stretch.cpp /Fe:signalsmith_stretch.exe > build_windows.log 2>&1
set "CODE=%errorlevel%"
echo exit %CODE% >> build_windows.log
if not "%CODE%"=="0" (type build_windows.log & exit /b %CODE%)
del /q signalsmith_stretch.obj 2>nul
copy /y signalsmith_stretch.exe "%HERE%..\..\signalsmith_stretch.exe" > nul
echo built "%HERE%..\..\signalsmith_stretch.exe"
