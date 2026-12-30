# Cellphone Price Prediction

A machine learning regression application that estimates a cellphone's price from its hardware specifications. The project includes a trained model, preprocessing artifacts, and a Streamlit interface for entering device specifications and generating a price estimate.

## Project Overview

Cellphone prices are influenced by several hardware characteristics, including memory, processing power, display properties, camera specifications, battery capacity, and physical dimensions. This project uses these features to estimate a device's price.

- **Problem type:** Supervised machine learning — regression
- **Interface:** Streamlit
- **Prediction target:** Cellphone price
- **Displayed units:** Original target units; the source dataset currency has not been verified

## Input Features

The Streamlit application accepts the following specifications:

| Feature | Description |
|---|---|
| Sale | Sale-related feature used by the model |
| Weight | Device weight in grams |
| Resolution | Display resolution in pixels |
| PPI | Display pixel density (pixels per inch) |
| CPU Core | Number of processor cores |
| CPU Frequency | Processor frequency in GHz |
| Internal Memory | Internal storage in GB |
| RAM | RAM capacity in GB |
| Rear Camera | Rear camera resolution in MP |
| Front Camera | Front camera resolution in MP |
| Battery | Battery capacity in mAh |
| Thickness | Device thickness in mm |

## Repository Structure

```text
ML-Project-3_Cellphone-Price-Prediction/
├── Cellphone_Price_Prediction.pkl
├── Model_Columns.pkl
├── Scaler.pkl
├── app.py
└── requirements.txt
```

| File | Purpose |
|---|---|
| `Cellphone_Price_Prediction.pkl` | Trained regression model |
| `Model_Columns.pkl` | Expected model feature names and column order |
| `Scaler.pkl` | Fitted feature scaler |
| `app.py` | Streamlit prediction interface |
| `requirements.txt` | Python dependencies |

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/anikettiwari670-alt/ML-Project-3_Cellphone-Price-Prediction.git
cd ML-Project-3_Cellphone-Price-Prediction
```

### 2. Create and activate a virtual environment (recommended)

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, enter the cellphone specifications, and click **Predict** to obtain the model's estimated price.

## Prediction Workflow

The current application performs the following steps:

1. Collects the cellphone specifications through Streamlit input widgets.
2. Converts the entered values into a Pandas DataFrame.
3. Renames the input fields to match the feature names expected by the model.
4. Applies `log1p` transformations to selected skewed features.
5. Reorders and aligns the input columns using `Model_Columns.pkl`.
6. Scales the features using the saved scaler.
7. Passes the processed input to the trained regression model.
8. Displays the predicted price.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Notes and Limitations

- **Training materials are not included:** The current repository does not contain the original dataset or training notebook. The data source, target-variable units, training procedure, model-selection process, and evaluation results therefore cannot be independently verified from the repository contents.
- **Currency and units:** The app formats the prediction with a dollar sign. Confirm that the model's target variable was trained in USD before interpreting the output as a US-dollar price.
- **Feature definitions:** The meaning and units of the `Sale` feature should be explained in the training documentation. It is not self-explanatory from the app interface.
- **Input validation:** The current interface permits values that may not represent realistic cellphone specifications. Predictions outside the training data's feature ranges may be unreliable.
- **Model performance:** No accuracy or regression metric is reported here because verified evaluation results are not included.
- **Serialized model files:** Only load pickle/Joblib files from sources you trust. Deserializing untrusted files can execute code.

## Future Improvements

- Add the original dataset and a reproducible training notebook, subject to the dataset's licence.
- Document the model algorithm, training workflow, target units, and feature definitions.
- Report MAE, RMSE, and R² on a held-out test set.
- Add sensible input ranges and validation based on the training data.
- Include sample device specifications and screenshots of the application.
- Add automated tests for preprocessing and prediction.

---

This project is intended for educational and portfolio purposes.
