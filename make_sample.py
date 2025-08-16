from datetime import date, timedelta
import math
import random
import pandas as pd

# Generate ~180 days of sample data ending today
END = date.today()
DAYS = 180
rng = [END - timedelta(days=i) for i in range(DAYS)][::-1]

base_gb = 75.0
growth_per_day = 0.12
seasonal_amp = 1.4
noise_sd = 0.6

rows = []
last_stats = None
last_vacuum = None
last_vacuum_day = None

for i, d in enumerate(rng):
    # Disk usage with trend + weekly seasonality + noise
    val = max(0.0, base_gb + i * growth_per_day + seasonal_amp * math.sin(2 * math.pi * i / 7) + random.gauss(0, noise_sd))

    # Workload
    inserted = max(0, int(random.gauss(50000, 7000)))
    updated = max(0, int(inserted * random.uniform(0.15, 0.30)))
    deleted = max(0, int(inserted * random.uniform(0.05, 0.12)))

    # Assume weekly stats gather on Saturday
    if d.weekday() == 5:
        last_stats = d

    # Vacuum roughly every 32-42 days
    if last_vacuum_day is None or (d - last_vacuum_day).days >= int(random.uniform(32, 42)):
        last_vacuum_day = d
        last_vacuum = d
    else:
        last_vacuum = None

    rows.append(
        {
            "date": d.isoformat(),
            "disk_used_gb": round(val, 3),
            "rows_inserted": inserted,
            "rows_updated": updated,
            "rows_deleted": deleted,
            "stats_last_analyzed_at": last_stats.isoformat() if last_stats else "",
            "vacuum_ran_at": last_vacuum.isoformat() if last_vacuum else "",
        }
    )

pd.DataFrame(rows).to_csv("sample_data.csv", index=False)
print("Wrote sample_data.csv with", len(rows), "rows")

