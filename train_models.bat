@echo off
title Train AI/ML Rainfall & Flood Models
echo =====================================================================
echo  Retraining AI/ML Rainfall & Flood Inundation Prediction Models
echo =====================================================================
echo.
echo [Step 1/2] Training Model 1: Rainfall Regressor & Classifier...
python -m src.rainfall_model
echo.
echo [Step 2/2] Training Model 2: Flood Inundation Multi-Class Classifier...
python -m src.flood_model
echo.
echo =====================================================================
echo  Models Retrained and Saved to models/ Directory!
echo =====================================================================
pause
