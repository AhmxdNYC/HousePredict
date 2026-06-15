# HousePredict — Linear Regression Housing Price Estimator

Predicts house prices from square footage using a linear regression model trained
on a 30-row housing dataset.

## Files

| File | Description |
|---|---|
| `housing.py` | Main program |
| `housing_data.csv` | 30-row dataset (Size sqft → Price $) |
| `data_scatter.png` | Generated scatter plot |
| `regression_fit.png` | Generated regression line plot |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python housing.py
```

## What it does

1. Loads `housing_data.csv` with pandas
2. Prints summary stats (mean, median, min, max, std)
3. Saves a scatter plot → `data_scatter.png`
4. Trains a linear regression model with scikit-learn
5. Prints slope, intercept, and R² score
6. Saves a regression line plot → `regression_fit.png`
7. Lets you enter any house size (sqft) to get a price prediction

## Sample output

```
Equation   : Price = 212.10 × Size + -208.21
Slope      : $212.10 per sqft
R² score   : 0.9970
Fit quality: Excellent (R² ≥ 0.95)

House size (sqft): 2000
→ Estimated price for 2,000 sqft: $423,995
```
