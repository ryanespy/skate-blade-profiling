# Blade probing

`main2.py` imports `run_probing_workflow` from
`experiments/probing_workflow.py`. Serial motion and measurement collection live
in `experiments/blade_probe.py`. The earlier CSV workflow remains available as
`main2.run_csv()`.

Start with acquisition and G-code generation:

```powershell
python main2.py --x-position 320
```

Choose the X end for the actual blade and available travel. Without `--x-end`,
the scan stops at X=0 as its lower bound. Three consecutive
misses stop it sooner, including three misses before the first contact.

Sequence:

1. Home negative Z and then negative X using `output/homing.gcode` (`$23=5`).
   Zero is the backed-off position, not the pressed switch position.
2. Begin at Z=0 (override with `--z-start`) and the requested absolute X.
3. Probe in positive Z toward the ceiling `z_max_mm` (set in `probe_and_cut()`, 20 mm)
   or the configured Z travel bound, whichever is lower.
   GRBL's `G38.3` stops on electrical contact. The reported `PRB` result
   determines success; `Pn:P` is checked for unexpected initial contact.
4. Record the contact in homed work coordinates. Retract 2 mm in negative Z by default,
   then advance negative X by `x_step_mm` (set in `probe_and_cut()`, 1 mm). Retraction is clipped at the travel boundary.
   The next probe starts at this retracted height.
5. On a miss, retract to that attempt's starting height. A contact resets the
   miss counter. The configured Z travel also bounds every probe stroke.
6. Stop after three consecutive misses or the X boundary. Return to initial Z.
7. Save successful measurements in `data/probe_TIMESTAMP.csv` (`x_mm,z_mm`).
   The matching `_attempts.csv` records contacts and misses. Files are flushed
   after each sample so completed measurements survive a later failure.
8. With at least three contacts, fit the existing smoothing spline and generate
   `output/blade_profile.gcode`. Measurements are sorted by increasing X for fitting; the generated path runs in negative X. No inches conversion or coordinate translation
   is applied to these measured points.

After generation, `main()` displays the measurements and fitted curve. Close
the plot window to see the terminal prompt:

```text
Execute the generated grinding path? [Y/n]:
How many cutting passes? (1 or more):
```

Enter Y (or press Enter) to execute, or n to exit with the files saved.
No `--cut` argument is needed or accepted. The serial connection remains open
through the plot and prompt. Accepting returns X to the first offset path point
at initial Z, approaches its fitted height, executes, then retracts.
No second home or serial reset occurs.
After accepting, enter a positive whole number of passes. The first pass uses
the offset base path, and each additional pass adds +0.05 mm Z (0, +0.05, +0.10,
and so on). The `z_max_mm` ceiling applies only to probing, not cutting.
Multi-pass cuts start in positive X and reverse direction each pass. At each
shared endpoint, Z advances by 0.05 mm before X reverses. After the final pass,
Z retracts to its initial height.
All cutting paths are checked against configured travel before
cutting starts, and saved as `blade_profile_pass_1.gcode`, `_pass_2.gcode`, etc.
The wheel contact point is +37 mm X and -2 mm Z relative to the probe tip.
After fitting, the generated motor path is shifted -37 mm X and +2 mm Z;
raw measurements remain unchanged. Edit `x_offset_mm` and `z_offset_mm` in
`main2.py`'s `main()`; they are passed into `run_probing_workflow`. These are
physical wheel-minus-probe offsets; the motor path subtracts both values.
Tool radius compensation and cutting depth are not inferred. Check that the
shifted path remains within physical travel before accepting the cut prompt.
The sender checks the offset path against configured X/Z travel before moving.

Defaults (all feeds in mm/min):

Edit the six feed variables in `main2.py`'s `main()` to change speeds when
using the Play arrow. They are passed to `run_probing_workflow`. Command-line
feed options can override the four non-homing values. The two homing feeds
replace `$24` and `$25` as the homing file is sent, without editing the file;
these settings persist on the controller.

| Setting | Value |
| --- | --- |
| Initial X | 320 mm |
| Initial Z | 0 mm |
| X spacing | `x_step_mm`, 1 mm |
| Absolute Z probing ceiling | `z_max_mm`, 20 mm from homed zero |
| Contact retract | 2 mm (`--retract-mm`) |
| Probing | 145 (`--probe-feed`) |
| X positioning/scan | 650 (`--x-feed`) |
| Z position/retract | 550 (`--travel-feed`) |
| Fitted path | 300 (`--cut-feed`) |
| Homing search | 600 (`$25` in homing.gcode) |
| Homing precision approach | 530 (`$24` in homing.gcode) |

The workflow sets `$13=0` and `$10=1` to report machine positions in millimeters;
these controller settings persist. Verify `$130`, `$132`, `$27`, both limit
switches, and that the probe reports `Pn:P` only on contact before a first run.
On errors or Ctrl+C the workflow requests feed hold. That is not an emergency
stop and does not automatically retract or reset the controller.

Simulated verification (no hardware movement):

```powershell
python -m unittest discover -s tests -p test_blade_probe.py
```


