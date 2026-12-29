@echo off
rem Builds assets/cloth/solver.dll
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0..\.."
if not exist work\cloth mkdir work\cloth
cl /nologo /O2 /fp:fast /arch:AVX2 /EHsc /openmp /std:c++17 /LD src\build\cloth_solver.cpp /Fo:work\cloth\ /Fe:work\cloth\solver.dll && python src\build\cloth_sim.py install
