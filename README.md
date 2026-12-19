# AutoValue AI 🚗
### Intelligent Used Car Price Prediction System

AutoValue AI is a machine learning web application that estimates used car resale prices in India using historical CarDekho vehicle data. It provides an interactive Streamlit dashboard, vehicle valuation, market analytics and model evaluation.

## Features

- **Dashboard:** Vehicle statistics, brand-wise prices, fuel and transmission distribution, and median price by manufacturing year.
- **Price Prediction:** Brand → Model Family → Variant selection, specification auto-fill, estimated price in INR and lakhs, and similar vehicles.
- **Market Analytics:** Interactive Plotly charts, vehicle filters and searchable dataset.
- **Model Performance:** Model comparison, held-out actual versus predicted prices and feature importance.

## Technologies

Python, Pandas, NumPy, Scikit-learn 1.5.1, Streamlit, Plotly and Joblib.

## Machine Learning Results

| Model | GroupKFold CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| Ridge Regression | 0.6798 | 0.7022 | ₹1,40,488 | ₹2,64,251 |
| **Random Forest** | **0.8203** | **0.8729** | **₹85,616** | **₹1,72,640** |

Random Forest was selected using grouped cross-validation. The evaluation uses a grouped held-out split by vehicle name (1,415 test records). An R² of 0.8729 means the model explains approximately 87.29% of price variation in the held-out test set.

## Dataset

- Source: [CarDekho Vehicle Dataset v3 — Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)
- Original records: 8,128
- Cleaned records: 6,702
- Brands: 31
- Manufacturing year range: 1994–2020
- Target: Selling price (INR)

Refer to the original dataset listing for its license and attribution requirements.

## Installation and Usage

Open a terminal in the project folder. Python 3.10 is recommended.

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Run the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser. If the port is already in use, run:

```bash
python -m streamlit run app.py --server.port 8502
```

### 3. Retrain the model (optional)

The trained model and evaluation results are included. Retraining is only necessary if you want to regenerate them or if the model files are missing.

```bash
python train_model.py
```

### 4. Run tests (optional)

```bash
python test_app.py
python test_streamlit.py
```

## Project Structure

```text
Auto-Value AI/
├── app.py
├── preprocessing.py
├── train_model.py
├── test_app.py
├── test_streamlit.py
├── requirements.txt
├── README.md
├── Auto-ValueAI_Final_Report.pdf
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── logo.svg
│   └── style.css
├── dataset/
│   ├── Car details v3.csv
│   └── cleaned_data.csv
├── models/
│   └── car_price_model.joblib
├── results/
│   ├── model_metrics.json
│   └── test_predictions.csv
└── screenshots/
    ├── SS-1.png
    ├── SS-2.png
    ├── SS-3.png
    ├── SS-4.png
    └── SS-5.png
```

## Application Screenshots and Report

The [screenshots folder](screenshots/) contains application screenshots. The [final project report](Auto-ValueAI_Final_Report.pdf) includes the project overview, dataset description, methodology, model results and actual UI screenshots.

## Limitations

Predictions are estimates derived from historical data, not live market valuations. Actual prices may vary based on vehicle condition, location, market demand and other factors. Vehicles or specifications with limited historical coverage may have less reliable estimates.

## Academic Project

Developed as a B.Tech Computer Science and Engineering project at Silver Oak University.
