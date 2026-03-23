# Ridge Regression Factor Weighting — HK Stocks

Dynamic multi-factor portfolio construction using rolling Ridge Regression on Hong Kong equities.

## What This Does

Traditional multi-factor models assign equal weight to each factor. This project replaces fixed weights with data-driven weights that adapt monthly to changing market conditions.

**The problem:** An equal-weight combination of Momentum, Reversal, and Low Volatility factors gets dragged down when one or two factors underperform. In the 2022–2024 HK market, Reversal (Sharpe ~0.93) vastly outperformed the other two (both negative), yet equal weighting gave all three the same influence.

**The solution:** Ridge Regression learns optimal factor weights from the trailing 12 months of data, then applies those weights to the next month. The rolling window lets the model track regime changes — a factor that worked in 2023 Q1 may not work in 2024 Q3.

## Methodology

- **Universe:** 20 Hang Seng Index constituents, daily data 2022–2024
- **Factors:** 20-day Momentum, 5-day Short-term Reversal, 20-day Low Volatility — all cross-sectionally z-score normalized
- **Model:** Ridge Regression (L2 regularization) with 12-month rolling training window
- **Portfolio:** Long top 5 / Short bottom 5, equal-weighted within each leg
- **Evaluation:** Sharpe Ratio, Maximum Drawdown, Rank IC / ICIR, alpha sensitivity analysis

## Results

### Performance Comparison
![factor report](results/factor_report_p02.png)

### Factor Weight Dynamics
![rolling weights](results/rolling_weights.png)

### Alpha Sensitivity
![alpha tuning](results/alpha_tuning.png)

## Key Findings

- Ridge successfully identifies Reversal as the dominant factor and down-weights Momentum and Low Volatility
- Factor weights shift meaningfully over time — all three were negative in early 2023, then Volatility and Reversal turned positive through 2024
- The model is relatively insensitive to the alpha hyperparameter due to the already-small magnitude of learned coefficients
- Rolling training avoids look-ahead bias and captures market regime transitions

## Usage

```bash
pip install -r requirements.txt
python ml_factor_weighting.py
```

Outputs are saved to the working directory: `factor_report_p02.png`, `rolling_weights.png`, `alpha_tuning.png`.

## Project Structure

```
├── ml_factor_weighting.py   # Full pipeline: data → factors → Ridge → backtest → plots
├── requirements.txt
├── results/
│   ├── factor_report_p02.png
│   ├── rolling_weights.png
│   └── alpha_tuning.png
└── README.md
```

## References

- Grinold & Kahn, *Active Portfolio Management* — IC/ICIR framework
- Hastie et al., *Elements of Statistical Learning* — Ridge Regression theory
- 石川, *因子投资：方法与实践* — Factor investing in Chinese markets
