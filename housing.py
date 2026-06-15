"""
HousePredict — Linear Regression Housing Price Estimator
=========================================================
Loads a housing dataset (CSV), trains a linear regression model,
visualises the data and model fit, and lets the user predict
prices for custom house sizes.

Usage:
    python housing.py

Output files:
    data_scatter.png   — raw data scatter plot
    regression_fit.png — data + fitted regression line

Required libraries: pandas, matplotlib, scikit-learn, numpy
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")           # save-to-file backend, works in all environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ── Configuration ──────────────────────────────────────────────────────────────
CSV_FILE = "housing_data.csv"
COL_SIZE  = "Size (sqft)"
COL_PRICE = "Price ($)"


# ── 1. Load Dataset ────────────────────────────────────────────────────────────
def load_data(filepath: str = CSV_FILE) -> pd.DataFrame:
    """
    Read the housing CSV file into a pandas DataFrame.

    Validates that the required columns exist and drops rows
    that contain missing values in those columns.

    Raises:
        FileNotFoundError  — if the CSV file cannot be found.
        ValueError         — if required columns are absent.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset file not found: '{filepath}'\n"
            "Please place 'housing_data.csv' in the same directory."
        )

    df = pd.read_csv(filepath)

    required = {COL_SIZE, COL_PRICE}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {missing}\n"
            f"Expected: '{COL_SIZE}' and '{COL_PRICE}'"
        )

    before = len(df)
    df = df.dropna(subset=[COL_SIZE, COL_PRICE])
    if len(df) < before:
        print(f"  [!] Dropped {before - len(df)} row(s) with missing values.")

    print(f"  Loaded {len(df)} records from '{filepath}'.")
    return df


# ── 2. Explore Data ────────────────────────────────────────────────────────────
def explore_data(df: pd.DataFrame) -> None:
    """
    Print summary statistics (count, mean, min, max, std) for
    house size and price columns.
    """
    print("\n--- Dataset Summary ---")
    print(f"  Total records : {len(df)}")

    for col, label, unit in [
        (COL_SIZE,  "House Size", "sqft"),
        (COL_PRICE, "Price",      "$"),
    ]:
        s = df[col].describe()
        print(f"\n  {label}:")
        print(f"    Mean   : {s['mean']:>12,.0f} {unit}")
        print(f"    Median : {df[col].median():>12,.0f} {unit}")
        print(f"    Min    : {s['min']:>12,.0f} {unit}")
        print(f"    Max    : {s['max']:>12,.0f} {unit}")
        print(f"    Std    : {s['std']:>12,.0f} {unit}")


# ── 3. Plot Raw Data ───────────────────────────────────────────────────────────
def plot_data(df: pd.DataFrame, outpath: str = "data_scatter.png") -> str:
    """
    Create a labelled scatter plot of house size vs. price and
    save it to a PNG file.

    Returns the path of the saved file.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        df[COL_SIZE], df[COL_PRICE] / 1_000,
        color="steelblue", alpha=0.75, edgecolors="white", s=65,
    )
    ax.set_xlabel("House Size (sqft)", fontsize=12)
    ax.set_ylabel("Price ($000s)", fontsize=12)
    ax.set_title("Housing Dataset — Size vs. Price", fontsize=14)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath


# ── 4. Train Model ─────────────────────────────────────────────────────────────
def train_model(df: pd.DataFrame) -> LinearRegression:
    """
    Fit a linear regression model using scikit-learn.

    Prints the slope (coefficient), intercept, and R² score.
    Returns the trained LinearRegression object.
    """
    X = df[[COL_SIZE]].values    # 2-D array required by sklearn
    y = df[COL_PRICE].values

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)
    r2     = r2_score(y, y_pred)

    print("\n--- Linear Regression Model ---")
    print(f"  Equation   : Price = {model.coef_[0]:,.2f} × Size + {model.intercept_:,.2f}")
    print(f"  Slope      : ${model.coef_[0]:,.2f} per sqft")
    print(f"  Intercept  : ${model.intercept_:,.2f}")
    print(f"  R² score   : {r2:.4f}")

    if r2 >= 0.95:
        quality = "Excellent (R² ≥ 0.95)"
    elif r2 >= 0.80:
        quality = "Good (R² ≥ 0.80)"
    elif r2 >= 0.60:
        quality = "Moderate"
    else:
        quality = "Poor — consider a non-linear model"
    print(f"  Fit quality: {quality}")

    return model


# ── 5. Plot Model Fit ──────────────────────────────────────────────────────────
def plot_model_fit(
    df: pd.DataFrame,
    model: LinearRegression,
    outpath: str = "regression_fit.png",
) -> str:
    """
    Overlay the fitted regression line on the scatter plot of the data
    and save the result to a PNG file.

    Returns the path of the saved file.
    """
    X    = df[COL_SIZE].values
    y    = df[COL_PRICE].values

    # Smooth line across the observed size range
    x_line = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)
    y_line = model.predict(x_line)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        X, y / 1_000,
        color="steelblue", alpha=0.75, edgecolors="white",
        s=65, label="Actual data",
    )
    ax.plot(
        x_line, y_line / 1_000,
        color="tomato", linewidth=2.5, label="Regression line",
    )
    ax.set_xlabel("House Size (sqft)", fontsize=12)
    ax.set_ylabel("Price ($000s)", fontsize=12)
    ax.set_title("Linear Regression Fit — House Size vs. Price", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(outpath, dpi=130)
    plt.close(fig)
    return outpath


# ── 6. Predict Price ───────────────────────────────────────────────────────────
def predict_price(model: LinearRegression) -> None:
    """
    Interactive prediction loop.

    Prompts the user for a house size in sqft, validates the input,
    and displays the predicted price.  Repeats until the user types
    'done', 'exit', or 'q'.
    """
    print("\n--- Price Predictor ---")
    print("  Enter a house size (sqft) to get a price estimate.")
    print("  Type 'done' to finish.\n")

    while True:
        raw = input("  House size (sqft): ").strip()

        if raw.lower() in ("done", "exit", "quit", "q"):
            print("  Predictor closed.")
            break

        if not raw:
            print("  Please enter a value.\n")
            continue

        try:
            size = float(raw)
        except ValueError:
            print("  Invalid input — please enter a number (e.g. 1500).\n")
            continue

        if size <= 0:
            print("  Size must be greater than zero.\n")
            continue

        if size > 100_000:
            print("  That size seems unrealistically large. Please try again.\n")
            continue

        predicted = model.predict([[size]])[0]
        print(f"  → Estimated price for {size:,.0f} sqft: ${predicted:,.0f}\n")


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    """
    Orchestrate the full pipeline:
      load → explore → plot data → train → plot fit → predict.
    """
    print("=" * 58)
    print("  HousePredict — Linear Regression Price Estimator")
    print("=" * 58)

    # Step 1 — Load
    try:
        df = load_data()
    except (FileNotFoundError, ValueError) as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)

    # Step 2 — Explore
    try:
        explore_data(df)
    except Exception as e:
        print(f"[WARNING] Could not display statistics: {e}")

    # Step 3 — Plot raw data
    try:
        path = plot_data(df)
        print(f"\n  Scatter plot saved  → {path}")
    except Exception as e:
        print(f"[WARNING] Scatter plot failed: {e}")

    # Step 4 — Train
    try:
        model = train_model(df)
    except Exception as e:
        print(f"\n[ERROR] Model training failed: {e}")
        sys.exit(1)

    # Step 5 — Plot regression fit
    try:
        path = plot_model_fit(df, model)
        print(f"  Regression plot saved → {path}")
    except Exception as e:
        print(f"[WARNING] Regression plot failed: {e}")

    # Step 6 — Interactive predictions
    predict_price(model)

    print("\n  All done. Open the PNG files to view the visualisations.")
    print("=" * 58)


if __name__ == "__main__":
    main()
