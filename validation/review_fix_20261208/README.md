# 8 Dec 2026: review fix of the dataset comparison (v3.7.1-v3.7.3), numbers and charts only

An independent check of the earlier review findings on `validation/datasets_deep_20261124/` and
`validation/datasets_stroke_20261124/`. Every number below was recomputed here. The old folders and the
`/home/claude/work` inputs are unchanged. Working outputs are in `/home/claude/work/fix/`.

## What changed in the method

1. **Swing peak: one peak per stride.** Our cycles run from one detected swing peak to the next, so the old
   feature (`max` over 0-15 % and 86-100 %, or `C.max(1)`) took the larger of two different peaks. Healthy and stroke
   curves are periodic and rotated to their single peak, so the same window holds one peak. Fair rule: for our
   cycles, only the opening peak (0-15 %), so each detected peak counts once per stride. For healthy and stroke
   curves the rule is unchanged. The healthy curves are stride averages; in Lencioni, the peak of the heel-strike-aligned mean is only
   0.24 deg below the mean of the stride peaks, so that averaging adds no meaningful bias.
2. **Stride cap.** The validation cut used 0.7-2.5 s (`ours.py`), while `train_angle_model.py` documents
   0.7-3.5 s. Our walker strides are long: with 3.5 s, normal-like passes go from 21 to 30 and iPad cycles from 53 to 104.
   The median stride goes from 2.17 to 2.57 s (2.67 s with a 4.5 s cap). **Primary set: 3.5 s cap** (`ours_recut.py`, which
   uses no retraining and the saved v3.7.0 predictions). The 2.5 s set reproduces the old cycles exactly and is
   reported as `cap25` in `results.json`.
3. **Pace.** A 2.57 s stride gives 0.47 m/s on Moreira's stride-speed relation and 0.34 m/s on a fit to Lencioni's
   cadence and speed. These relations are for walking without a walker, so our pace is only known to be about
   0.35-0.55 m/s.
4. **Speed trend:** a random-intercept model by subject (ML) with a cluster bootstrap replaces OLS on
   subject-bin points.
5. **Equivalence:** a joint bootstrap resamples our passes and the healthy people together.

## Old -> new

| # | Finding | Verdict | Old | New (3.5 s cap, fair peak; [2.5 s cap]) |
|---|---|---|---|---|
| 1 | Swing peak takes the larger of two peaks | CONFIRMED | 53.4 / 47.4 / 53.0 (iPad / Pi L / Pi R) | 50.1 / 45.7 / 48.7 [48.5 / 42.4 / 48.2] |
| 2 | Two cut-offs mixed | CONFIRMED (also: 5th vs 2.5th percentile) | stroke 70 % below 48.9; our normal passes above 46.6: 81 / 70 / 67 % | cut 48.9: stroke 70 %, ours 63 / 44 / 58 %; speed-matched p5 48.1: stroke 66 %, ours 70 / 44 / 58 %; stiff passes below: 100 % at every cut |
| 3 | Lab-to-lab mixes speed and age | CONFIRMED | 83 pairs, median 5.1, p90 8.4 | adults, speeds within 0.15 m/s: 30 pairs, median 3.7, p90 6.0, max 7.2; only those up to 1.0 m/s: 16 pairs, median 4.3, p90 6.5; children 7 pairs, median 4.1. Ours vs 4 slow references: iPad 5.0-5.8 (69th percentile of slow pairs), Pi L 7.1-7.8 (94-100th), Pi R 6.1-7.4 (81-100th) |
| 4a | Pi error = range compression (slope 0.78) | PARTLY | slope ~0.78, zero-mean SD 5.3 / 6.3 | L: slope 0.97 (90 % CI 0.76-1.18), residual SD 5.7, bias -3.1 (-5.1..-1.1), 20 passes; R: 0.89 (0.74-1.04), 4.4, -0.8 (-2.5..1.2), 15 passes [L 0.75 (0.44-1.07), R 0.84 (0.68-0.98)]. Compression is not established; the slope depends on the peak rule and the cycle set |
| 4b | Detection AUC | CONFIRMED (overstated) | 0.84; 0.80-0.81 with Pi error; 54-58 % caught at 95 % specificity | no device error: lower-peak leg (both groups, 2 legs) 0.81, Nside 0.76, Pside 0.51; Pi, 1 pass: 0.77-0.78 / 0.74-0.75 / 0.52; 3 passes: 0.79-0.80 / 0.76 / 0.52. Caught at 95 % specificity (cut-off set on device readings): 50-54 %. With the lab cut-off on Pi readings, specificity is only 69 % (L) / 83 % (R). **Fair headline: AUC about 0.75-0.78 per pass (0.81 at best)** |
| 5 | Stiff vs normal AUC circular for the iPad | CONFIRMED | 0.99 / 0.97 / 0.97 (cycles) | iPad: not reportable (the iPad peak defines the classes). Pi, pass level: L 1.00 (16 normal vs 4 stiff passes), R 0.97 (12 vs 3); cycle level 0.95 / 0.94. Deliberately exaggerated stiff walking, 3-4 stiff passes |
| 6 | Asymmetry from different passes | CONFIRMED | Pi L-R bias 3.5, threshold 7.2 | Device L-R offset on matched passes -2.3 +- 1.7 [-0.9 +- 2.2]; device SD of one L-pass minus one R-pass difference 7.2 deg (as large as the threshold); observed pass-to-pass SD 11.7. Healthy walkers flagged above 7.2: 41 % (1 pass per leg), 24 % (4), 19 % (8) with device error only. Threshold 7.2 itself has a 90 % CI of 5.6-12.8 (n = 41). **Not usable as it stands** |
| 7 | Equivalence | CONFIRMED | "within +-5 deg vs 3 of 4 references" (point estimates) | 90 % CIs fully inside +-5: old 1 of 36, new **0 of 36** [0]; point estimates inside: swing peak 1 / 0 / 1 of 4 (old 3 / 0 / 3) |
| 8 | Lencioni regression | PARTLY | 56.5 +- 9.9 (95 %), cut 46.6 | mixed model at 0.55 m/s: 57.1 (SE 1.0; cluster bootstrap 1.1), person SD 5.3, p5 48.5, p2.5 46.8; at 0.47 m/s: 56.7, p5 48.1. The point value barely moves, but it is **extrapolated**: 6 adults (15 trials) below 0.6 m/s, 3 below 0.5, 1 subject-bin point below 0.6 |
| 9a | Pi-left bias 3 vs 6 deg | CONFIRMED | -3.2 (passes) and "6 deg low" (cycle means) | Matched passes: -3.1 (-5.1..-1.1) [-1.5]. The 4.4-6.2 deg comes from comparing different cycle sets |
| 9b | 451 healthy | CONFIRMED | 451 | 430 used (235 adults + 195 children); the 21 Lencioni children were never used |
| 9c | "Furthest" statement | CONFIRMED | slide: furthest = Helwig treadmill 11.0 / 13.4 / 12.1 | over all conditions: Moreira 1.11 m/s, 12.9 / 14.2 / 13.9 (Helwig is only the furthest of the panels shown) |
| 9d | Stride cap and speed | CONFIRMED | 0.7-2.5 s, stride 2.17 s, 0.55 m/s | 0.7-3.5 s: 2.57 s, 0.47 m/s (Moreira) / 0.34 m/s (Lencioni cadence fit) |

Curve gap with the full stride set (RMSE vs Moreira 0.42/0.56, Fukuchi 0.49, Lencioni <0.8, Van Criekinge):
iPad 5.0-7.0 (old 5.1-7.1), Pi L 7.1-8.2 (old 8.3-9.7), Pi R 6.1-8.3 (old 7.3-8.9). Percentile among healthy people:
iPad 56-83, Pi L 74-89, Pi R 69-89 (old 62-87 / 80-100 / 80-94). Stance minimum: 5.3 / 8.4 / 6.7 (old 6.2 / 9.1 / 9.2).

## What still holds and what does not

Holds: same curve shape as healthy walking; stance knee more bent than healthy; every stiff pass is below every
healthy limit; the iPad curve gap is inside healthy person-to-group spread; the Pi curve gap is at the upper edge of
speed-matched lab-to-lab differences.

Withdraw or reword:
- "Swing peak within +-5 deg of healthy": no 90 % CI lies inside +-5 deg. The fair swing peak is 3-13 deg below
  slow healthy walking.
- "67-81 % of our normal passes above the limit": 44-75 % depending on signal and cut-off. A single healthy tester
  walking with the walker is often below the healthy limit.
- "AUC 0.84 / about 0.80 with our error": 0.81 without device error, and about 0.75-0.78 for one Pi pass. It depends on the leg
  label: with the `Pside` label the AUC is 0.51.
- "Stiff vs normal AUC 0.97-0.99": the iPad number is circular. The Pi number is 0.97-1.00 on 3-4 stiff passes.
- "Calibrate the 3.5 deg L-R bias, then use 7.2 deg": the noise of one pass pair (SD 7.2) is the bigger problem.
- "0.55 m/s", "451 healthy", "Pi left about 6 deg low", "furthest = Helwig": use the corrected values above.

## Files

- `scripts/ours_recut.py <cap_s> <out.pkl>`: re-cuts our cycles from the saved predictions.
- `scripts/fix_analysis.py`: all numbers (`results.json`, keys `cap35` = primary, `cap25` = old cycle set, `old` =
  copied old values) and figures r1-r6. Run both with `python3 -I` from `/tmp`.
- `figures/`: r1 peak definition, r2 stroke map with both cut-offs, r3 Pi error model, r4 detection AUC by leg
  definition, r5 speed-matched lab-to-lab, r6 speed trend (mixed model).

Limits: one healthy tester; few passes (12-20 per Pi knee); the iPad MoveNet reference is not ground truth, so the
Pi error model is relative to the iPad, and the OLS slope is attenuated by the iPad's own noise.
