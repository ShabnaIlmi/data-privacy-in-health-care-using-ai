@echo off
setlocal
cd /d "%~dp0"
rem run_all.log holds the timing lines evaluate.py reads ("<step> done HH:MM:SS in Ns"), same format as run_all.sh
call :stamp
echo start %NOW_T%> run_all.log
echo === python prep_demo.py "D:/cbfl_demo/eicu/" "D:/cbfl_demo/" ===
python prep_demo.py "D:/cbfl_demo/eicu/" "D:/cbfl_demo/"
if errorlevel 1 (echo FAILED at: python prep_demo.py "D:/cbfl_demo/eicu/" "D:/cbfl_demo/" & pause & exit /b 1)
echo === python make_splits.py ===
python make_splits.py
if errorlevel 1 (echo FAILED at: python make_splits.py & pause & exit /b 1)
cd code
echo === python cbfl_server_autoencoder.py ===
python cbfl_server_autoencoder.py
if errorlevel 1 (echo FAILED at: python cbfl_server_autoencoder.py & pause & exit /b 1)

call :stamp
set T0=%NOW_S%
echo === python centralsite.py ===
python centralsite.py
if errorlevel 1 (echo FAILED at: python centralsite.py & pause & exit /b 1)
call :done central

call :stamp
set T0=%NOW_S%
echo === python singlesite.py -id=1 ===
python singlesite.py -id=1
if errorlevel 1 (echo FAILED at: python singlesite.py -id=1 & pause & exit /b 1)
echo === python singlesite.py -id=2 ===
python singlesite.py -id=2
if errorlevel 1 (echo FAILED at: python singlesite.py -id=2 & pause & exit /b 1)
echo === python singlesite.py -id=3 ===
python singlesite.py -id=3
if errorlevel 1 (echo FAILED at: python singlesite.py -id=3 & pause & exit /b 1)
call :done single

call :stamp
set T0=%NOW_S%
echo === python server.py -mt avg ===
python server.py -mt avg
if errorlevel 1 (echo FAILED at: python server.py -mt avg & pause & exit /b 1)
call :done avg

call :stamp
set T0=%NOW_S%
echo === python server.py -mt cbfl ===
python server.py -mt cbfl
if errorlevel 1 (echo FAILED at: python server.py -mt cbfl & pause & exit /b 1)
call :done cbfl

cd ..
echo ALLDONE>> run_all.log
echo === python evaluate.py ===
python evaluate.py
if errorlevel 1 (echo FAILED at: python evaluate.py & pause & exit /b 1)
echo ALL DONE - see evaluation_table.csv
pause
exit /b 0

rem ---- helpers ----
:stamp
rem sets NOW_S (seconds since 1970) and NOW_T (HH:mm:ss)
for /f "tokens=1,2" %%a in ('powershell -NoProfile -Command "'{0} {1}' -f [DateTimeOffset]::Now.ToUnixTimeSeconds(), (Get-Date -Format HH:mm:ss)"') do (
    set "NOW_S=%%a"
    set "NOW_T=%%b"
)
exit /b 0

:done
rem %1 = step name; appends "<step> done HH:MM:SS in Ns" to run_all.log
call :stamp
set /a ELAPSED=NOW_S-T0
echo %1 done %NOW_T% in %ELAPSED%s>> "%~dp0run_all.log"
echo %1 done %NOW_T% in %ELAPSED%s
exit /b 0
