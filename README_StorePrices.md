# DDS8555 Assignment 8 – Store Sales (Time Series Forecasting)

This folder contains the GitHub upload package for the **Store Sales – Time Series Forecasting** Kaggle competition.

## Contents

- `build_store_prices_models_M1_M4.py`  
  Python script that loads the Kaggle store sales training data from `Additional/data`
  and builds four forecasting models:
    - **Model 1 – ETS** style exponential smoothing
    - **Model 2 – ARIMA‑like** differenced mean model
    - **Model 3 – NaiveLast** (yesterday's value)
    - **Model 4 – MA7** (7‑day moving average)

  The script writes one CSV per model in the repo root:

    - `StorePrices_Model1_ETS.csv`  
    - `StorePrices_Model2_ARIMA.csv`  
    - `StorePrices_Model3_NaiveLast.csv`  
    - `StorePrices_Model4_MA7.csv`  

  Each file contains two columns: `date` and `transactions_forecast`.

- `StorePrices_Model1_ETS.csv` – Model 1 date‑level forecasts.  
- `StorePrices_Model2_ARIMA.csv` – Model 2 date‑level forecasts.  
- `StorePrices_Model3_NaiveLast.csv` – Model 3 date‑level forecasts.  
- `StorePrices_Model4_MA7.csv` – Model 4 date‑level forecasts.  

- `requirements` – minimal Python package list used for the models.

- `Additional/figs/StoreSales_Kaggle_Submissions.png` – screenshot of the final
  Kaggle submissions page for the Store Sales competition.

- `Additional/data/.keep-data` – placeholder so the empty data folder is tracked by Git.  
- `Additional/figs/.keep-figs` – placeholder for figures.  
- `Additional/outputs/.keep-outputs` – placeholder for any future output tables.  
- `Additional/submissions/.keep-submissions` – placeholder for Kaggle submission CSVs.

## How to reproduce the forecasts

1. Download the original Kaggle Store Sales CSVs (`train.csv`, `test.csv`, `stores.csv`,
   `holidays_events.csv`, `oil.csv`, `transactions.csv`) into `Additional/data`.
2. Install the Python libraries listed in `requirements`.
3. Run:

   ```bash
   python build_store_prices_models_M1_M4.py
   ```

4. Use the generated `StorePrices_Model*_*.csv` files together with Kaggle's `test.csv`
   and `sample_submission.csv` (in R or Python) to construct submission files with
   columns `id,sales`, clipping any negative values at zero.
