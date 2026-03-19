"""
Enhanced Wall Street EDA Dataset Pipeline
==========================================
Purpose: Build a comprehensive dataset for analysing the relationship between
major fiscal policy shifts, executive regime changes, and S&P 500 volatility
regimes from the 2008 Financial Crisis through the 2026 'Policy Reversal' era.

Data Sources:
- yfinance (Yahoo Finance API) for all market data
- All 11 SPDR Select Sector ETFs (GICS sectors of S&P 500)
- Major US market indices (S&P 500, Dow Jones, NASDAQ, Russell 2000)
- VIX (CBOE Volatility Index)
- Treasury/Bond ETFs for yield curve sensitivity
- Policy-sensitive individual equities across banking, tech, energy, defence, healthcare

Regime Classification:
- Bush (GFC): Pre-Obama, covering the financial crisis period
- Obama (Recovery): ARRA stimulus, Dodd-Frank, ACA era
- Trump I (Tax Cuts/COVID): TCJA, trade wars, CARES Act
- Biden (Inflation/Tech): IRA, CHIPS Act, inflation tightening
- Trump II (OBBBA/Tariffs): One Big Beautiful Bill Act, tariff escalation

Major Fiscal Legislation Timeline (sourced from Congress.gov, Federal Reserve History,
Tax Foundation, and Committee for a Responsible Federal Budget):
- Economic Stimulus Act of 2008 (P.L. 110-185)
- TARP / Emergency Economic Stabilization Act (P.L. 110-343), Oct 2008
- American Recovery and Reinvestment Act of 2009 (P.L. 111-5)
- Dodd-Frank Wall Street Reform Act (P.L. 111-203), Jul 2010
- Budget Control Act of 2011 (P.L. 112-25), Aug 2011
- American Taxpayer Relief Act of 2012 (P.L. 112-240), Jan 2013
- Tax Cuts and Jobs Act of 2017 (P.L. 115-97), Dec 2017
- CARES Act (P.L. 116-136), Mar 2020
- American Rescue Plan Act of 2021 (P.L. 117-2), Mar 2021
- Infrastructure Investment and Jobs Act (P.L. 117-58), Nov 2021
- Inflation Reduction Act of 2022 (P.L. 117-169), Aug 2022
- CHIPS and Science Act of 2022 (P.L. 117-167), Aug 2022
- One Big Beautiful Bill Act / OBBBA (P.L. 119-21), Jul 2025

Author: Dexter (Herald College, Semester 6 - Big Data Module)
Date: March 2026
"""

import yfinance as yf
import pandas as pd
import os
import sys
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================

START_DATE = "2007-01-01"  # Pre-crisis baseline for context
END_DATE = "2026-03-13"
OUTPUT_DIR = "outputs"

# --- Ticker Definitions ---
# Each category is defined with its tickers and a label for the 'Category' column.

TICKER_GROUPS = {
    # Core Market Indices
    "Market_Index": [
        "^GSPC",   # S&P 500
        "^DJI",    # Dow Jones Industrial Average
        "^IXIC",   # NASDAQ Composite
        "^RUT",    # Russell 2000 (small-cap, sensitive to domestic fiscal policy)
    ],

    # Volatility
    "Volatility": [
        "^VIX",    # CBOE Volatility Index (the 'fear index')
    ],

    # SPDR Select Sector ETFs (all 11 GICS sectors of the S&P 500)
    # These decompose market-wide movements into sector-level responses,
    # which is essential for analysing how fiscal policy affects different
    # parts of the economy. Inception dates vary:
    # XLK, XLF, XLE, XLV, XLI, XLB, XLP, XLU, XLY: Dec 1998
    # XLRE: Oct 2015
    # XLC: Jun 2018
    "Sector_ETF": [
        "XLK",     # Technology
        "XLF",     # Financials
        "XLE",     # Energy
        "XLV",     # Health Care
        "XLI",     # Industrials
        "XLB",     # Materials
        "XLP",     # Consumer Staples
        "XLU",     # Utilities
        "XLY",     # Consumer Discretionary
        "XLRE",    # Real Estate
        "XLC",     # Communication Services
    ],

    # Treasury and Bond ETFs (fiscal policy directly impacts yields)
    "Bond_ETF": [
        "TLT",     # iShares 20+ Year Treasury Bond ETF
        "IEF",     # iShares 7-10 Year Treasury Bond ETF
        "SHY",     # iShares 1-3 Year Treasury Bond ETF
        "HYG",     # iShares iBoxx High Yield Corporate Bond ETF
        "LQD",     # iShares Investment Grade Corporate Bond ETF
    ],

    # Policy-Sensitive Individual Equities
    # Banking/Finance: directly impacted by Dodd-Frank, TARP, stress tests
    "Banking": [
        "JPM",     # JPMorgan Chase
        "GS",      # Goldman Sachs
        "BAC",     # Bank of America
        "C",       # Citigroup
        "WFC",     # Wells Fargo
    ],

    # Technology: affected by trade wars, CHIPS Act, tariffs
    "Technology": [
        "AAPL",    # Apple
        "MSFT",    # Microsoft
        "GOOGL",   # Alphabet
        "NVDA",    # NVIDIA
        "AMZN",    # Amazon
    ],

    # Energy: impacted by IRA clean energy credits, OBBBA rollback, sanctions
    "Energy": [
        "XOM",     # ExxonMobil
        "CVX",     # Chevron
        "COP",     # ConocoPhillips
        "SLB",     # Schlumberger (now SLB)
    ],

    # Defence: sensitive to military spending and geopolitical tension
    "Defence": [
        "LMT",     # Lockheed Martin
        "RTX",     # RTX Corporation (formerly Raytheon)
        "NOC",     # Northrop Grumman
        "GD",      # General Dynamics
    ],

    # Healthcare: ACA, IRA drug pricing, OBBBA Medicaid changes
    "Healthcare": [
        "UNH",     # UnitedHealth Group
        "JNJ",     # Johnson & Johnson
        "PFE",     # Pfizer
        "ABBV",    # AbbVie
    ],
}

# --- Presidential Regime Definitions ---
# Transition dates are inauguration dates (20th January).

REGIMES = [
    ("2007-01-01", "2009-01-20", "Bush (GFC)"),
    ("2009-01-20", "2017-01-20", "Obama (Recovery)"),
    ("2017-01-20", "2021-01-20", "Trump I (Tax Cuts/COVID)"),
    ("2021-01-20", "2025-01-20", "Biden (Inflation/Tech)"),
    ("2025-01-20", "2027-01-01", "Trump II (OBBBA/Tariffs)"),
]

# --- Major Fiscal Legislation ---
# Each entry: (column_name, signing_date, public_law_number, short_description)
# Sources: Congress.gov, Federal Reserve History (federalreservehistory.org),
#          Tax Foundation (taxfoundation.org), CRFB (crfb.org)

MAJOR_LAWS = [
    ("ESA_2008",        "2008-02-13", "P.L. 110-185", "Economic Stimulus Act of 2008"),
    ("TARP_2008",       "2008-10-03", "P.L. 110-343", "Emergency Economic Stabilization Act (TARP)"),
    ("ARRA_2009",       "2009-02-17", "P.L. 111-5",   "American Recovery and Reinvestment Act"),
    ("Dodd_Frank_2010", "2010-07-21", "P.L. 111-203", "Dodd-Frank Wall Street Reform Act"),
    ("BCA_2011",        "2011-08-02", "P.L. 112-25",  "Budget Control Act of 2011 (Sequestration)"),
    ("ATRA_2013",       "2013-01-02", "P.L. 112-240", "American Taxpayer Relief Act of 2012"),
    ("TCJA_2017",       "2017-12-22", "P.L. 115-97",  "Tax Cuts and Jobs Act"),
    ("CARES_2020",      "2020-03-27", "P.L. 116-136", "CARES Act (COVID Relief)"),
    ("ARP_2021",        "2021-03-11", "P.L. 117-2",   "American Rescue Plan Act"),
    ("IIJA_2021",       "2021-11-15", "P.L. 117-58",  "Infrastructure Investment and Jobs Act"),
    ("CHIPS_2022",      "2022-08-09", "P.L. 117-167", "CHIPS and Science Act"),
    ("IRA_2022",        "2022-08-16", "P.L. 117-169", "Inflation Reduction Act"),
    ("OBBBA_2025",      "2025-07-04", "P.L. 119-21",  "One Big Beautiful Bill Act"),
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def assign_regime(date):
    """Assign presidential/fiscal regime based on date."""
    for start, end, label in REGIMES:
        if pd.Timestamp(start) <= date < pd.Timestamp(end):
            return label
    return "Unknown"


def add_law_flags(df):
    """Add binary indicator columns for each major fiscal legislation.
    The flag is 1 for all dates on or after the signing date, 0 before.
    This allows analysis of pre/post effects of each law.
    """
    for col_name, signing_date, _, _ in MAJOR_LAWS:
        df[col_name] = (df["Date"] >= pd.Timestamp(signing_date)).astype(int)
    return df


def flatten_columns(df):
    """Flatten MultiIndex columns from yfinance output.

    yfinance can return columns as:
    - Simple: ['Open', 'High', 'Low', 'Close', 'Volume']
    - MultiIndex: [('Open','AAPL'), ('High','AAPL'), ...] for single ticker
    - MultiIndex: [('AAPL','Open'), ('AAPL','High'), ...] when group_by='ticker'

    This function normalises all cases to simple column names.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    # Determine which level holds the price labels (Open, High, Low, Close, Volume)
    price_labels = {"Open", "High", "Low", "Close", "Volume", "Adj Close"}
    level_0_vals = set(df.columns.get_level_values(0))
    level_1_vals = set(df.columns.get_level_values(1))

    if level_0_vals & price_labels:
        # Price labels are in level 0: ('Close', '^VIX') -> take level 0
        df.columns = [col[0] for col in df.columns]
    elif level_1_vals & price_labels:
        # Price labels are in level 1: ('^VIX', 'Close') -> take level 1
        df.columns = [col[1] for col in df.columns]
    else:
        # Fallback: just take level 0
        df.columns = [col[0] for col in df.columns]

    return df


def download_group(tickers, group_name, start, end):
    """Download OHLCV data for a group of tickers and add category metadata.

    Returns a long-format DataFrame with columns:
    Date, Ticker, Open, High, Low, Close, Volume, Category
    """
    print(f"\n  Downloading {group_name}: {tickers}")
    try:
        raw = yf.download(tickers, start=start, end=end, group_by="ticker", threads=True)
    except Exception as e:
        print(f"  ERROR downloading {group_name}: {e}")
        return pd.DataFrame()

    if raw.empty:
        print(f"  WARNING: No data returned for {group_name}")
        return pd.DataFrame()

    frames = []

    if len(tickers) == 1:
        # Single ticker: yfinance returns a DataFrame (possibly with MultiIndex cols)
        ticker = tickers[0]
        temp = raw.copy().reset_index()
        print(f"  DEBUG [{ticker}] columns before flatten: {list(temp.columns)}")
        temp = flatten_columns(temp)
        temp["Ticker"] = ticker
        temp["Category"] = group_name
        needed = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "Category"]
        available = [c for c in needed if c in temp.columns]
        frames.append(temp[available])
    else:
        # Multiple tickers with group_by='ticker': top level is ticker symbol
        for ticker in tickers:
            try:
                # Check if ticker exists in the first level of the MultiIndex
                if isinstance(raw.columns, pd.MultiIndex):
                    available_tickers = raw.columns.get_level_values(0).unique()
                    if ticker not in available_tickers:
                        print(f"  WARNING: {ticker} not found in downloaded data")
                        continue
                    temp = raw[ticker].copy().reset_index()
                else:
                    # Flat columns (unusual for multi-ticker but handle it)
                    temp = raw.copy().reset_index()

                temp = flatten_columns(temp)
                temp["Ticker"] = ticker
                temp["Category"] = group_name
                needed = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume", "Category"]
                available = [c for c in needed if c in temp.columns]
                frames.append(temp[available])
            except Exception as e:
                print(f"  WARNING: Could not process {ticker}: {e}")

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    # Drop rows where Close is NaN (no trading data)
    if "Close" in result.columns:
        result = result.dropna(subset=["Close"])
    else:
        print(f"  WARNING: 'Close' column missing for {group_name}. Columns found: {list(result.columns)}")
    print(f"  Got {len(result):,} rows for {group_name}")
    return result


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    print("=" * 70)
    print("ENHANCED WALL STREET EDA DATASET PIPELINE")
    print(f"Date Range: {START_DATE} to {END_DATE}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Count total tickers
    all_tickers = []
    for group, tickers in TICKER_GROUPS.items():
        all_tickers.extend(tickers)
    print(f"\nTotal tickers to download: {len(all_tickers)}")
    print(f"Expected rows (approx): {len(all_tickers)} tickers x ~4,800 trading days = ~{len(all_tickers) * 4800:,}")

    # Download each group
    all_frames = []
    for group_name, tickers in TICKER_GROUPS.items():
        df = download_group(tickers, group_name, START_DATE, END_DATE)
        if not df.empty:
            all_frames.append(df)

    if not all_frames:
        print("\nERROR: No data downloaded. Exiting.")
        sys.exit(1)

    # Combine all data
    print("\n" + "=" * 70)
    print("COMBINING AND ENRICHING DATA")
    print("=" * 70)

    combined = pd.concat(all_frames, ignore_index=True)
    print(f"Combined raw rows: {len(combined):,}")

    # Ensure Date is datetime
    combined["Date"] = pd.to_datetime(combined["Date"])

    # Remove timezone info if present
    if combined["Date"].dt.tz is not None:
        combined["Date"] = combined["Date"].dt.tz_localize(None)

    # Sort by Date and Ticker
    combined = combined.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    # Add regime labels
    print("Adding presidential regime labels...")
    combined["Regime"] = combined["Date"].apply(assign_regime)

    # Add fiscal legislation binary flags
    print("Adding fiscal legislation flags...")
    combined = add_law_flags(combined)

    # Forward fill any remaining NaN values in OHLCV
    combined = combined.ffill()

    # Final row count
    print(f"\nFinal dataset rows: {len(combined):,}")
    print(f"Unique tickers: {combined['Ticker'].nunique()}")
    print(f"Date range: {combined['Date'].min()} to {combined['Date'].max()}")

    # Summary by category
    print("\nRows by Category:")
    for cat, count in combined.groupby("Category").size().items():
        print(f"  {cat:20s}: {count:>8,}")

    print("\nRows by Regime:")
    for regime, count in combined.groupby("Regime").size().items():
        print(f"  {regime:30s}: {count:>8,}")

    # Save output
    csv_path = os.path.join(OUTPUT_DIR, "wall_street_eda_dataset.csv")
    combined.to_csv(csv_path, index=False)
    print(f"\nDataset saved to: {csv_path}")
    print(f"File size: {os.path.getsize(csv_path) / (1024*1024):.1f} MB")

    # Also save a metadata file documenting the laws
    meta_path = os.path.join(OUTPUT_DIR, "fiscal_legislation_metadata.csv")
    meta_df = pd.DataFrame(MAJOR_LAWS, columns=["Column_Name", "Signing_Date", "Public_Law", "Description"])
    meta_df.to_csv(meta_path, index=False)
    print(f"Metadata saved to: {meta_path}")

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()