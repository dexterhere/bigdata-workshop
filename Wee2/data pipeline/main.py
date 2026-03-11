import yfinance as yf
import pandas as pd
import os

# data point config
TICKER = "^GSPC"
START_DATE = "2008-01-01"
END_DATE = "2026-03-11"
OUTPUT_DIR = "outputs"


if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

print(f"Fetching data from {TICKER} to {OUTPUT_DIR}")
df = yf.download(TICKER, start=START_DATE, end=END_DATE)

# Term and Polices explicit mention for president/regime change
def get_regime(date):
    if date < pd.Timestamp('2009-01-20'): return 'Bush (GFC)'
    elif date < pd.Timestamp('2017-01-20'): return 'Obama (Recovery)'
    elif date < pd.Timestamp('2021-01-20'): return 'Trump I (Tax Cuts/COVID)'
    elif date < pd.Timestamp('2025-01-20'): return 'Biden (Inflation/Tech)'
    else: return 'Trump II (OBBBA/Tariffs)'

# Reset index to make Date column
df.reset_index(inplace=True)
df['Regime'] = df['Date'].apply(get_regime)

# major law events
major_laws = {
    "Dodd_Frank_2010": '2010-07-21',
    "TCJA_Tax_Cuts_2017": '2017-12-22',
    "CARES_Act_2020": '2020-03-27',
    "Inflation_Reduction_Act_2022": '2022-08-16',
    "OBBBA_Act_2025": '2025-07-04'
}

for law, date in major_laws.items():
    df[law] = (df['Date'] >= pd.Timestamp(date)).astype(int)

df = df.ffill()

file_path = os.path.join(OUTPUT_DIR, "wall_street_eda_dataset.csv")
df.to_csv(file_path, index=False)
print(f"Pipeline Complete! File saved to {file_path}")

