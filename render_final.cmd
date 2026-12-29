@echo off
rem Renders the finished film to out\final.mp4 (1920 x 822, 24 fps, with sound). Asks nothing.
rem Finished frames stay in out\frames: run it again to continue after a stop.
rem Short test:  render_final.cmd --frames 1400-1403 --no-build --out out/frames_test
cd /d "%~dp0"
C:\Python315\python.exe tools\film.py --final %*
