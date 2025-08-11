# Global Mutual Fund & ETF Planner (Prototype)

This is a Streamlit prototype for a global mutual fund/ETF planner. It demonstrates:
- Auto/manual universe of funds/ETFs
- Lump-sum and SIP modelling
- Risk-based allocation suggestions (Safe/Balanced/Aggressive)
- Heuristic Elliott & Kondratiev overlays on price charts
- Monte Carlo projection and simple backtest simulation
- News via Google News RSS (no API key required)
- Click a fund for detailed view, charts, downloads

## Files
- `app.py` - main Streamlit app
- `requirements.txt` - Python dependencies
- `sample_universe.csv` - example ETF/fund list
- `README.md` - this file

## Run locally
```bash
python -m venv venv
# activate venv then
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push the project to a public GitHub repo and deploy on Streamlit Community Cloud (share.streamlit.io).

## Notes & Limitations
- Uses free data (yfinance). Some mutual funds may not be available on Yahoo Finance.
- News comes from Google News RSS and may vary by query relevance.
- Indicators (Elliott/Kondratiev) are heuristic and for educational purposes only.
- Tax rules and "richest people" indicators are not exhaustive or financial advice.
