import os
import glob
import math
import pandas as pd


def find_column(df, keyword):
	"""Return the first column name in df that contains keyword (case-insensitive), or None."""
	key = keyword.lower()
	for c in df.columns:
		if key in c.lower():
			return c
	return None


def compute_eco_score_df(df):
	"""Compute an eco-friendly score (0-100) for each row of df and return the series.

	The score is a heuristic combining RPM, throttle, engine load and fuel trim:
	  - lower RPM, lower throttle and lower engine load increase the score
	  - large fuel trim deviations reduce the score

	If a column is missing it is treated as zero (no penalty).
	"""
	# sensible maxima for normalization
	RPM_MAX = 6000.0
	THROTTLE_MAX = 100.0
	LOAD_MAX = 100.0
	FUEL_TRIM_MAX = 100.0

	rpm_col = find_column(df, 'rpm')
	thr_col = find_column(df, 'throttle')
	load_col = find_column(df, 'engine_load')
	ft_col = find_column(df, 'fuel_trim')

	rpm = df[rpm_col].fillna(0.0) if rpm_col is not None else 0.0
	throttle = df[thr_col].fillna(0.0) if thr_col is not None else 0.0
	load = df[load_col].fillna(0.0) if load_col is not None else 0.0
	fuel_trim = df[ft_col].fillna(0.0) if ft_col is not None else 0.0

	# normalize (keep within 0..1)
	rpm_n = (rpm / RPM_MAX).clip(0, 1)
	thr_n = (throttle / THROTTLE_MAX).clip(0, 1)
	load_n = (load / LOAD_MAX).clip(0, 1)
	ft_n = (fuel_trim.abs() / FUEL_TRIM_MAX).clip(0, 1)

	# weights (sum to 1)
	w_rpm = 0.35
	w_thr = 0.25
	w_load = 0.30
	w_ft = 0.10

	penalty = (w_rpm * rpm_n) + (w_thr * thr_n) + (w_load * load_n) + (w_ft * ft_n)

	score = (1.0 - penalty) * 100.0
	score = score.clip(0, 100)
	return score


def aggregate_and_score(input_dir: str, output_csv: str):
	files = sorted(glob.glob(os.path.join(input_dir, '*.csv')))
	if not files:
		print(f'No CSV files found in {input_dir}')
		return

	dfs = []
	for fpath in files:
		try:
			df = pd.read_csv(fpath, skipinitialspace=True)
		except Exception as e:
			print(f'Failed reading {fpath}: {e}')
			continue

		# compute score and add columns
		try:
			df['eco_score'] = compute_eco_score_df(df)
		except Exception as e:
			print(f'Error computing eco score for {fpath}: {e}')
			df['eco_score'] = float('nan')

		# per request: do not add a `source_file` column
		dfs.append(df)

	if not dfs:
		print('No dataframes to concatenate.')
		return

	combined = pd.concat(dfs, ignore_index=True, sort=False)

	# write combined CSV
	combined.to_csv(output_csv, index=False)
	print(f'Wrote combined data with eco scores to: {output_csv}')


if __name__ == '__main__':
	base_dir = os.path.dirname(__file__)
	data_dir = os.path.join(base_dir, 'obdiidata')
	# write combined CSV to repository root as requested
	out_file = os.path.join(base_dir, 'combined_eco_scores.csv')

	aggregate_and_score(data_dir, out_file)

