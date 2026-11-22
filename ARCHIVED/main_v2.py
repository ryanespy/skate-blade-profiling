"""Run the raw circular-arc fitter on a real probe CSV."""

from pathlib import Path
import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import matplotlib.pyplot as plt

from main_vFinal import load_probe_csv
from src.raw_line_fit import fit_raw_profile


def plot_probe_fit(points, result):
    fig, (ax, error_ax) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True,
        gridspec_kw={'height_ratios': [3, 1]})
    ax.scatter(points[:, 0], points[:, 1], s=10, color='black', label='Measured points')
    bounds = np.r_[points[0, 0], result['transition_points'][:, 0], points[-1, 0]]
    for i, radius in enumerate(result['radii']):
        selected = (points[:, 0] >= bounds[i]) & (points[:, 0] <= bounds[i + 1])
        arc = result['fitted_points'][selected]
        if i:
            arc = np.vstack((result['transition_points'][i - 1], arc))
        if i < len(result['radii']) - 1:
            arc = np.vstack((arc, result['transition_points'][i]))
        ax.plot(arc[:, 0], arc[:, 1], linewidth=2,
                label=f"Arc {i + 1}: R={radius:.3f} mm ({radius / 25.4:.3f} in); "
                      f"length={result['arc_lengths'][i]:.3f} mm")
    joins = result['transition_points']
    ax.plot(joins[:, 0], joins[:, 1], 'rx', markersize=9, label='Transitions')
    ax.set(title=f"Raw arc fit: {len(result['radii'])} arcs; RMSE={result['rmse']:.5f} mm",
           ylabel='Z (mm)')
    ax.legend()
    error_ax.plot(points[:, 0], result['residuals_z'])
    error_ax.axhline(0, color='black', linewidth=0.7)
    error_ax.set(xlabel='X (mm)', ylabel='Measured - fit Z (mm)')
    for axis in (ax, error_ax):
        axis.grid(alpha=0.25)
    fig.tight_layout()
    plt.show()


def main():
    # Set THREE_RADII in src/raw_line_fit.py: True for three arcs, False for two.
    csv_path = Path(__file__).resolve().parent / 'data' / 'Real skate data 3.csv'
    input_in_inches = True  # False for mm CSVs; True converts both X and Z to mm.
    points = load_probe_csv(csv_path, input_in_inches=input_in_inches)
    result = fit_raw_profile(points)
    print(f'\nCSV: {csv_path}')
    print(f"CSV input units: {'inches (converted to mm)' if input_in_inches else 'mm'}")
    print(f"Fitted arcs: {len(result['radii'])}")
    print(f"Overall RMSE: {result['rmse']:.5f} mm")
    print(f"Maximum absolute Z residual: {np.max(np.abs(result['residuals_z'])):.5f} mm")
    for i, (radius, center) in enumerate(zip(result['radii'], result['centers'])):
        print(f'Arc {i + 1}: radius={radius:.3f} mm ({radius / 25.4:.3f} in); '
              f'center=({center[0]:.3f}, {center[1]:.3f}) mm; '
              f"length={result['arc_lengths'][i]:.3f} mm; "
              f"X span={result['section_x_spans'][i]:.3f} mm; "
              f"RMSE={result['section_rmse'][i]:.5f} mm; "
              f"points={result['section_point_counts'][i]}")
    for i, (x, z) in enumerate(result['transition_points'], start=1):
        print(f'Transition {i}: X={x:.3f}, Z={z:.3f} mm')
    for warning in result['warnings']:
        print(f'Warning: {warning}')
    plot_probe_fit(points, result)


if __name__ == '__main__':
    main()
