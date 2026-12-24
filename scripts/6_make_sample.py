"""Write the demo statement: a made-up person, with five payments planted by hand.

Deliberately does not use upi/simulate.py, so the demo is not the training data in disguise.
"""
from pathlib import Path

import numpy as np
import pandas as pd

r = np.random.default_rng(11)
rows = []


def pay(day, h, amt, who):
    rows.append((pd.Timestamp("2026-06-01") + pd.Timedelta(days=int(day), hours=float(h)), round(float(amt)), who))


for d in range(120):
    date = pd.Timestamp("2026-06-01") + pd.Timedelta(days=d)
    if date.day_of_week < 5:
        pay(d, r.normal(9.2, 0.3), r.choice([10, 15, 20]), "Sharma Tea Stall")
        if r.random() < 0.7:
            pay(d, r.normal(9.7, 0.3), r.integers(60, 180), "Uber India")
    if r.random() < 0.45:
        pay(d, r.normal(19, 1), r.integers(80, 700), "Krishna General Store")
    if r.random() < 0.3:
        pay(d, r.normal(20.5, 0.8), r.integers(180, 620), r.choice(["Swiggy", "Zomato"]))
    if r.random() < 0.2:
        pay(d, r.uniform(11, 21), r.integers(50, 900), f"{r.choice(['Sai', 'Om', 'New', 'Royal', 'City'])} {r.choice(['Medical', 'Bakery', 'Stationers', 'Juice Centre', 'Garments'])}")
    if r.random() < 0.12:
        pay(d, r.uniform(12, 22), r.choice([200, 300, 500, 1000]), "Rahul Patil")
    if date.day == 3:
        pay(d, 10.5, 9000, "Suresh Kulkarni Rent")
    if date.day == 8:
        pay(d, 18, r.integers(900, 1500), "MSEB Electricity")

pay(62, 15.4, 24999, "QuickPrize Rewards")                    # large, new payee
pay(78, 3.2, 4500, "Vikram Traders")                          # 3 am, new payee
for k, a in enumerate([1999, 1999, 2499, 1999, 2499, 1999]):  # burst within 15 minutes
    pay(95, 16.1 + k * 0.045, a, "GameZone Topup")
pay(104, 13.0, 6500, "Krishna General Store")                 # known shop, far above usual
pay(112, 11.0, 1, "KYC Helpdesk")                             # Rs 1 test, then a large payment
pay(112, 11.3, 18000, "KYC Helpdesk")

df = pd.DataFrame(rows, columns=["ts", "Amount (INR)", "Paid To"]).sort_values("ts")
df.insert(0, "Date", df.ts.dt.strftime("%d/%m/%Y"))
df.insert(1, "Time", df.ts.dt.strftime("%I:%M %p"))
out = Path(__file__).resolve().parents[1] / "sample_data/sample_statement.csv"
df.drop(columns="ts")[["Date", "Time", "Paid To", "Amount (INR)"]].to_csv(out, index=False)
print(len(df), "payments ->", out.name)
