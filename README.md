# Risk and Portfolio Management project

Omid Abolahrari, University of Padova

Monthly data from October 2016 to September 2026 for six stocks and a US Treasury bond fund. The script computes the returns, risk, CAPM, mean-variance optimization, sensitivity and out-of-sample results reported in the essay.

## How to run

Requires Python 3.10. Open a terminal in the unzipped folder (the one containing `requirements.txt`) and run:

```text
pip install -r requirements.txt
python project.py
```

The script uses the saved raw data in `data/raw/`, takes under a minute, and rewrites the files in `data/` and `outputs/`.

Optional: `python project.py --refresh` downloads the raw data again (internet needed). Providers can revise past data, so the results may then differ from the essay.

## Package versions

numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, statsmodels 0.15.0, matplotlib 3.10.9, yfinance 1.7.0 (the same as in `requirements.txt`).

## Data sources

- Yahoo Finance, through yfinance: MSFT, CL, XOM, ISP.MI, EURUSD=X, NVO, TM, IEF, ACWI and SPY.
- FRED: TB3MS (three-month Treasury bill rate) and GS10 (ten-year Treasury yield).

The raw files were last downloaded on 30 October 2026; the exact times are in `data/raw/download_info.txt`.

## Contents

- `project.py`: the analysis script.
- `data/raw/`: saved downloads from Yahoo Finance and FRED, dividend records and download times.
- `data/monthly_adjclose.csv` and `data/final_dataset_monthly.csv`: month-end prices and monthly returns with the risk-free rate (the final dataset used in the analysis).
- `outputs/tables/`: CSV results written by the script.
- `outputs/figures/`: the risk and return chart (Figure 1 in the essay).
