# 13 Dec 2026: first reference session after a real camera move (numbers only)

Cameras were knocked and re-mounted (spacing 92.5 -> 85 cm, yaw/pitch/roll changed by up to tens of degrees against the
22 Nov calibration). Board recalibration with `scripts/recalibrate.py` (board standing on the floor, spacing 85.1 cm vs
tape 85 cm). Pi recording `side_session_20261213_095054` (235 s, 9.3 fps); iPad `IMG_0026.MOV` (223 s) -> MoveNet
reference `session1_ref_ipad_movenet_clean.csv` (686 of 6682 frames filled in). Walks: slow, fast, stiff left leg, mixed, two
laps each; two knee bends at the start for the clock.

Purpose: test the v4 plane model at a camera position it was not trained on, with and without recalibration.
Session 2 (`side_session_20261213_101924`, 462 s; iPad `IMG_0027.MOV`, 473 s, 3129 of 14185 reference frames filled
in) was recorded after the cameras were glued and is used only as a test.

## Results (strict stride scoring, swing peak vs iPad; clocks aligned by the walking match, knee-bend r 0.74-0.75)

Session 1, 4 near-leg passes per leg (27 L / 42 R strides):

| model | L median / within 5 deg | R median / within 5 deg |
|---|---|---|
| v3 own-leg, trained on November only | 5.2 / 44 % | 5.2 / 48 % |
| v4 plane, 22 Nov planes (no recalibration) | 6.3 / 44 % | 9.9 / 10 % |
| v4 plane, 13 Dec floor-board planes | 6.7 / 33 % | 13.1 / 17 % |

The board recalibration made v4 worse at the new position: not usable as it stands. Two calibrations of the same
camera position (board hand-held vs standing on the floor) differ by 3-7 deg in the camera angles.

Session 2 (untouched test), 9 passes per leg (70 L / 82 R strides):

| model | L median / bias / within 5 deg | R median / bias / within 5 deg |
|---|---|---|
| v3, November only | 4.6 / -1.2 / 51 % | 8.7 / +7.3 / 30 % |
| v3 retrained on November + session 1 (`angle_model_v3_dec13`) | 5.1 / -4.4 / 47 % | 4.1 / +2.1 / 56 % |

The retrained model was installed on the Pi as the live model (13 Dec, previous model kept as
`config/angle_model_v370_nov.pkl`). Pooled leave-one-session-out over the 5 training sessions: L 4.5 deg / 55 %,
R 4.3 deg / 58 %.
