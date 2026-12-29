@echo off
rem Builds cache/crowd_cloth/hang.dll
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0..\.."
if not exist cache\crowd_cloth mkdir cache\crowd_cloth
cl /nologo /O2 /fp:fast /arch:AVX2 /EHsc /std:c++17 /LD src\build\crowd_cloth.cpp /Fo:cache\crowd_cloth\ /Fe:cache\crowd_cloth\hang.dll
