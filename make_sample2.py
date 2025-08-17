from datetime import date, timedelta
import math
import random
import argparse
import pandas as pd


def generate(days: int = 180) -> pd.DataFrame:
	END = date.today()
	rng = [END - timedelta(days=i) for i in range(days)][::-1]
	base_gb = 90.0
	growth_per_day = 0.10
	seasonal_amp = 1.6
	noise_sd = 0.7

	rows = []
	last_stats = None
	last_vacuum = None
	last_vacuum_day = None

	for i, d in enumerate(rng):
		val = max(0.0, base_gb + i * growth_per_day + seasonal_amp * math.sin(2 * math.pi * i / 7) + random.gauss(0, noise_sd))
		inserted = max(0, int(random.gauss(52000, 6000)))
		updated = max(0, int(inserted * random.uniform(0.15, 0.30)))
		deleted = max(0, int(inserted * random.uniform(0.05, 0.12)))

		if d.weekday() == 5:
			last_stats = d

		if last_vacuum_day is None or (d - last_vacuum_day).days >= int(random.uniform(30, 45)):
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
	return pd.DataFrame(rows)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--out", default="sample_data_2.csv")
	parser.add_argument("--days", type=int, default=200)
	args = parser.parse_args()
	df = generate(days=args.days)
	df.to_csv(args.out, index=False)
	print(f"Wrote {args.out} with {len(df)} rows")


if __name__ == "__main__":
	main()


