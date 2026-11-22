; Home negative Z first, then negative X; both switches are away from the motors.
; Requires GRBL firmware with HOMING_SINGLE_AXIS_COMMANDS enabled.
; Settings below persist; $23=5 selects negative X and negative Z homing.
; Search bounds use configured axis travel ($132 for Z, $130 for X).
; Verify both switches report correctly before running.
$22=1
$23=5
$24=530
$25=600
; Configured X travel in mm; the physical axis must support this distance.
$130=450
; Locate Z switch and complete the configured pull-off ($27).
$HZ
G21
G94
G54
G49
; Work zero is the pulled-off position, not the pressed switch position.
G92 Z0
; Only begin X homing after Z is homed and zeroed.
$HX
G92 X0
G90

