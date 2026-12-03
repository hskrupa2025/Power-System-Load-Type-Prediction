# Power System Load Type Prediction

Predict `Load_Type` (`Light_Load`, `Medium_Load`, or `Maximum_Load`) from 15-minute industrial power readings.

## Setup

1. Open a terminal in this project folder.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

## Run the notebook

```powershell
jupyter notebook Load_Type_Prediction.ipynb
```

In Jupyter, choose **Kernel -> Restart & Run All**. The notebook reads `data/load_data.csv`
and writes December test predictions to `outputs/test_predictions.csv`.

## Run the UI

```powershell
streamlit run app.py
```

The dashboard shows test metrics and per-class scores, predicts a single reading, and accepts a
CSV for batch predictions. Use `outputs/batch_prediction_sample.csv` or download the CSV template
in the app. Batch CSVs need a timestamp, usage, lagging reactive, leading reactive, and CO2 values;
`Load_Type` is optional and is not used as a model input. Keep readings in continuous 15-minute
intervals to calculate past-usage features correctly. Batch results can be downloaded as a CSV.

## Project features

- **Data preparation and EDA:** audit/repair timestamps, remove duplicates, handle corrupted sensor
  values, rebuild NSM, inspect class distributions and time-of-day patterns.
- **Feature engineering:** usage, reactive power, CO2, NSM, hour/day/weekend/season features, and
  backward-looking usage averages for the previous 1, 6, and 24 hours.
- **Validation and evaluation:** time-series cross-validation on earlier data; December 2018 is the
  held-out test month (2,976 readings). Compare baseline, logistic regression, random forest, and
  gradient boosting with accuracy, precision, recall, F1, confusion matrix, and error analysis.
- **Results:** selected gradient boosting model — accuracy **0.9953**, macro precision **0.9964**,
  macro recall **0.9931**, macro F1 **0.9948** on the held-out month.

The source dataset has 15-minute timestamps. Its CO2 column is named `CO2(tCO2)`; use that source
label rather than describing it as ppm unless the dataset documentation confirms that unit.

## Limitations

- The data covers one facility and one year; results may not generalize to other sites or periods.
- Evaluation uses December 2018 as the only held-out test month. Re-evaluate on newer data before
  relying on predictions operationally.
- Cleaning assumes the source's long-decimal sensor values are corrupted; other datasets may need
  different cleaning rules.
- Batch predictions work best with continuous 15-minute readings. The first rows may lack prior
  usage context, and the sample batch file is for demonstration, not independent evaluation.
- Predictions are estimates, not guaranteed labels; the model supports only the three classes shown.
