import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import pandas as pd
import zipfile

import pandas as pd
import zipfile
import io

import pandas as pd
import zipfile

from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


ZIP_PATH = "/Users/dennismcleaord/Desktop/GIT Projects/NYC taxi.zip"  # must end with .zip

with zipfile.ZipFile(ZIP_PATH, "r") as z:
    csv_files = sorted([f for f in z.namelist() if f.lower().endswith(".csv")])
    print("Found CSVs:", csv_files[:5], "..." if len(csv_files) > 5 else "")
    inner_csv = csv_files[0]
    print("Reading:", inner_csv)

    with z.open(inner_csv) as f:
        df = pd.read_csv(f)
        df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
df = df.dropna(subset=["tpep_pickup_datetime"])


print("Loaded rows:", len(df))
print("Columns:", list(df.columns)[:25])
print(df.head(3))



# Feature engineering
df["date"] = df["tpep_pickup_datetime"].dt.date

# Business KPIs
daily_kpi = (
    df.groupby("date")
    .agg(
        trips=("trip_distance", "count"),
        avg_fare=("fare_amount", "mean"),
        revenue=("total_amount", "sum")
    )
    .reset_index()
)

# Rolling statistics
daily_kpi["revenue_mean_7d"] = daily_kpi["revenue"].rolling(7).mean()
daily_kpi["revenue_std_7d"] = daily_kpi["revenue"].rolling(7).std()

# Anomaly detection (z-score)
daily_kpi["z_score"] = (
    (daily_kpi["revenue"] - daily_kpi["revenue_mean_7d"])
    / daily_kpi["revenue_std_7d"]
)

daily_kpi["anomaly"] = daily_kpi["z_score"].abs() > 3

# Plot
plt.figure(figsize=(12,5))
plt.plot(daily_kpi["date"], daily_kpi["revenue"], label="Daily Revenue")
plt.scatter(
    daily_kpi.loc[daily_kpi["anomaly"], "date"],
    daily_kpi.loc[daily_kpi["anomaly"], "revenue"],
    color="red", label="Anomaly"
)
plt.legend()
plt.title("Revenue KPI Drift & Anomaly Detection")
plt.tight_layout()
plt.savefig("outputs/kpi_anomalies.png")
plt.savefig(OUTPUT_DIR / "plot_name.png", dpi=150, bbox_inches="tight")
plt.close()




print("Anomalies detected:")
print(daily_kpi[daily_kpi["anomaly"]][["date", "revenue", "z_score"]])

df.to_csv(OUTPUT_DIR / "table_name.csv", index=False)



