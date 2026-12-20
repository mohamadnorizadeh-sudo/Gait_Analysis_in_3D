# 15 Dec 2026: gait-lab session, nine participants (summary numbers only)

Label of this state: **trained with 1 person** (live model `angle_model_v3_dec13`, feature version 3, trained only on
the developer's own walking at the glued camera position).

Nine participants (P001-P009, 6 male, 3 female, mostly loose trousers) each walked one continuous recording with the
rollator in a gait lab: 5-10 s standing, 3 knee bends, 5 squats, 4 laps normal, 2 laps slow, 1 lap stiff left, 1 lap
stiff right (6-8 m walkway). References: the lab's markerless system (8 synchronised OptiTrack Prime Color FS cameras,
knee flexion exported at 100 Hz, both legs, whole recording) and, for P002-P009, an iPad side view (MoveNet).
Raw recordings, videos and per-frame traces are not in this repository.

## Method
* Clock: the rollator's two knee-angle traces are slid against the lab's (0.1 s then 0.01 s steps), then a linear drift
  is fitted from 40 s windows. Correlation at the best offset 0.83-0.92.
* Strides are cut on the lab trace alone (minima 0.7-3.5 s apart, range >= 10 deg), per leg, walking only: anything
  within 2 s of both knees bent beyond 40 deg together (knee bends, squats) is excluded.
* Per stride: swing peak of the rollator (live model output in `angles.csv`) minus the lab's.

## Result, rollator (trained with 1 person) against the gait lab
| leg | strides | median abs peak error | bias | within 5 deg | within 10 deg | straight-knee bias |
|---|---|---|---|---|---|---|
| L | 544 | 8.1 | -8.7 | 28 % | 62 % | +6.3 |
| R | 506 | 7.6 | +2.2 | 35 % | 64 % | +7.2 |

Per participant: `summary_vs_gait_lab.csv` (system `pi`; system `ipad` = iPad against the lab: about 5 deg median,
half of strides within 5 deg, 85 % within 10 deg). Rollator against iPad: `summary_pi_vs_ipad.csv`.
Frame-wise: walking and standing RMSE 11-12 deg; knee bends and squats 21-32 deg (lab 83 deg read as 32 / 58 deg, L / R):
the model never saw deep flexion.

Scripts (paths are those of the analysis workspace): `scripts/score_live.py` (against iPad), `scripts/score_lab.py`.

## Next state: trained with 9 persons (estimate, no model installed yet)
`scripts/lopo9.py`: the same feature set (version 3) trained on eight participants with the lab angle as target and
tested on the ninth, for every participant (leave one participant out). Result in `lopo9_result.txt`.

| training frames | L median / within 5 / within 10 | R median / within 5 / within 10 |
|---|---|---|
| model trained with 1 person (live) | 8.1 / 28 % / 62 % | 7.6 / 35 % / 64 % |
| walking strides incl. stiff-knee | 4.6 / 52 % / 83 % | 5.8 / 44 % / 80 % |
| walking strides without stiff-knee | 4.6 / 52 % / 83 % | 5.6 / 47 % / 80 % |
| all frames incl. knee bends and squats | 4.4 / 56 % / 80 % | 6.0 / 43 % / 76 % |
