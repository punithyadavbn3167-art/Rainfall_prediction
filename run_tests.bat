@echo off
title Run System Test Suite
echo =====================================================================
echo  Running Automated Test Suite (Unit & Integration Tests)
echo =====================================================================
echo.
python -m unittest discover -s tests -v
echo.
pause
