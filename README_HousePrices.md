# DDS8555 Assignment 8 – House Prices (Advanced Regression Techniques)

This folder contains the GitHub upload package for the **House Prices – Advanced Regression Techniques**
Kaggle competition.

## Contents

- `build_house_prices_models_M1_M4.py`  
  Python script that trains four regression models on the Ames housing dataset:

    - **Model 1 – Linear Regression**
    - **Model 2 – Ridge Regression (cross‑validated alpha)**
    - **Model 3 – Random Forest Regressor**
    - **Model 4 – Gradient Boosting Regressor**

  The script performs simple preprocessing with numeric predictors, median imputation,
  and a log‑transform of `SalePrice`.  It writes four Kaggle‑format prediction files
  with columns `Id,SalePrice`:

    - `HousePrices_Model1_LinearRegression.csv`  
    - `HousePrices_Model2_Ridge.csv`  
    - `HousePrices_Model3_RandomForest.csv`  
    - `HousePrices_Model4_GradientBoosting.csv`  

- `HousePrices_Model1_LinearRegression.csv` – Model 1 predictions.  
- `HousePrices_Model2_Ridge.csv` – Model 2 predictions.  
- `HousePrices_Model3_RandomForest_Fixed.csv` – corrected Model 3 predictions.  
- `HousePrices_Model4_GradientBoosting.csv` – Model 4 predictions.  

- `requirements` – minimal Python package list used for model building.

- `Additional/figs/HousePrices_Kaggle_Submissions.png` – screenshot of the Kaggle
  submissions page for the House Prices competition.

- `Additional/data/.keep-data` – placeholder so the empty data folder is tracked by Git.  
- `Additional/figs/.keep-figs` – placeholder for figures.  
- `Additional/outputs/.keep-outputs` – placeholder for any future output tables.  
- `Additional/submissions/.keep-submissions` – placeholder for Kaggle submission CSVs.

## How to reproduce the predictions

1. Download `train.csv` and `test.csv` for the House Prices competition into
   `Additional/data`.
2. Install the Python libraries listed in `requirements`.
3. Run:

   ```bash
   python build_house_prices_models_M1_M4.py
   ```

4. Submit any of the generated `HousePrices_Model*_*.csv` files to Kaggle and
   compare scores with the screenshot in `Additional/figs`.
