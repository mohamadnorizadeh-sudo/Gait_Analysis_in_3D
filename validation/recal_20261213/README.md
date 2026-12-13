# 13 Dec 2026: first reference session after a real camera move (numbers only)

Cameras were knocked and re-mounted (spacing 92.5 -> 85 cm, yaw/pitch/roll changed by up to tens of degrees against the
22 Nov calibration). Board recalibration with `scripts/recalibrate.py` (board standing on the floor, spacing 85.1 cm vs
tape 85 cm). Pi recording `side_session_20261213_095054` (235 s, 9.3 fps); iPad `IMG_0026.MOV` (223 s) -> MoveNet
reference `ref_ipad_movenet_clean.csv` (686 of 6682 frames filled in). Walks: slow, fast, stiff left leg, mixed, two
laps each; two knee bends at the start for the clock.

Purpose: test the v4 plane model at a camera position it was not trained on, with and without recalibration.
Results are added below once measured on the Pi.
