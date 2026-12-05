"""Home and probe the blade, then stop. This script never grinds.

    python probe_only.py --serial COM7

Uses the same offsets and probing settings as main_vFinal.probe_and_cut() (x_step_mm,
z_max_mm, feeds). Saves data/probe_<time>.csv like a normal run, closes the connection,
then shows the fitted profile. To grind from that scan later, while the skate is still
clamped as it was:

    python grind_from_csv.py data/probe_<time>.csv --passes 1 --serial COM7
"""
import argparse
import sys

import main_vFinal
from experiments.probing_workflow import run_probing_workflow
from grind_from_csv import probe_and_cut_settings


def main(argv=None):
    parser = argparse.ArgumentParser(description='Home and probe the blade only; never grinds.')
    parser.add_argument('--serial', required=True, help='GRBL port, e.g. COM7 or /dev/ttyACM0')
    parser.add_argument('--no-plot', action='store_true', help='skip the profile window')
    args = parser.parse_args(argv)
    s = probe_and_cut_settings()
    above = s['z_above_last_mm']
    ceiling = (f'Z ceiling {s["z_max_mm"]:g} mm' if above is None else
               f'first touch up to Z {s["z_max_mm"]:g} mm, then at most {above:g} mm above the last contact')
    print(f'Probing from X {s["x_start_mm"]:g} mm toward X 0 every {s["x_step_mm"]:g} mm, {ceiling}, '
          f'drop {s["retract_mm"]:g} mm after each contact, probe feed {s["probe_feed"]:g} mm/min')
    if input('The machine will home, then probe the blade (no grinding). Type PROBE to start: ').strip() != 'PROBE':
        print('Nothing sent.')
        return

    sys.argv = [sys.argv[0], '--port', args.serial]   # run_probing_workflow reads its own options
    with run_probing_workflow(
            x_offset_mm=s['x_offset_mm'], z_offset_mm=s['z_offset_mm'],
            probe_feed=s['probe_feed'], travel_feed=s['travel_feed'], x_feed=s['x_feed'],
            cut_feed=s['cut_feed'], homing_search_feed=s['homing_search_feed'],
            homing_approach_feed=s['homing_approach_feed'], end_extension_mm=s['end_extension_mm'],
            x_step_mm=s['x_step_mm'], z_max_mm=s['z_max_mm'], x_start_mm=s['x_start_mm'],
            retract_mm=s['retract_mm'], z_above_last_mm=s['z_above_last_mm']) as job:
        kept = job.points[~job.fit['outlier_mask']]
        print(f'Probe saved: {job.csv_path}')
        print(f'{len(job.points)} contacts, X {job.points[0, 0]:g} to {job.points[-1, 0]:g} mm; '
              f'fit kept {len(kept)} (X {kept[0, 0]:g} to {kept[-1, 0]:g}), '
              f'RMSE {job.fit["fit_quality"]["rmse_mm"]:.5f} mm')
    print('Connection closed. Nothing was ground.')
    if not args.no_plot:
        main_vFinal.plot_probe_fit(job.points, job.fit)   # close the window to finish


if __name__ == '__main__':
    main()
