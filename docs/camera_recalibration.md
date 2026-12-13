# Camera recalibration after the cameras were moved (v3.8.0)

## Why
The learned knee-angle model reads the hip, knee and ankle points that the pose model finds in each camera image.
Until v3.7 (feature version 3) it used those **image pixels** directly, so it also learned *where the cameras were*.
When the walker is transported the cameras get knocked (13 Dec: camera spacing 92.5 -> 85 cm, cameras turned by
4-12 deg) and a version-3 model then gives biased angles. Only retraining against a new reference video fixed that.

The **plane model** (feature version 4) first maps each camera's points onto the leg's walking plane (the sagittal
plane) using the board calibration, and only then computes its features. After a camera moves, a new board
calibration (about 2 minutes) gives the new mapping, and the model sees the same leg geometry as before.

## What the board calibration does
`scripts/stereo_sagittal_calib.py` finds the 9x6 checkerboard in both cameras at the same time. From the board it
measures where each camera is and which way it looks, relative to the walker's left-right axis (the line between the
two cameras, averaged with the board's own left-right edge) and the vertical. From that it computes, for each camera
and each leg, the mapping from image pixels (after removing the fisheye lens distortion) to centimetres on the leg's
walking plane: x forward, y up. It writes `config/side_planes.json` (the mappings) and `config/stereo_board.json`
(the camera poses).

## The 2-minute procedure
1. Park the walker on a flat floor. Stand behind it in the usual place, or have a helper hold the board.
2. On the Pi, in the project folder, run:

       python3 scripts/recalibrate.py

   It stops a running side session, counts down 5 s, then captures 20 frames (5 s).
3. During the countdown hold the 9x6 board **upright in front of the knees, facing straight ahead** (towards the
   walker), so that **both** camera views show the whole pattern. Fingers only on the white border. Keep still until
   it says it is detecting.
4. It prints, frame by frame, how many frames each camera found. At least 8 of 20 frames must show the board in both
   cameras; otherwise nothing is changed and it asks you to try again (better light, whole pattern visible).
5. It prints the new camera spacing and angles next to the previous calibration. A change above 12 deg is flagged.
6. It backs up the old `config/side_planes.json` and `config/stereo_board.json` to `config/backups/<date_time>/`
   (checked byte for byte) and only then saves the new files. To undo, copy the backup files back.
7. Start the session again (desktop button or `scripts/start_side_session.sh`). The session prints a large warning if
   the plane calibration is missing or older than the latest board capture in `runs/stereo_calib/`.

Use `--dry-run` to see the comparison without saving. Board frames are kept in `runs/stereo_calib/<stamp>/`; they show
the user, so never commit them.

## What is corrected and what is not
Corrected (when the live model is a plane model, feature version 4):
- camera turned or shifted on the walker, within roughly the range the model was trained with (training adds
  simulated camera moves of up to +-12 deg and +-8 cm, and calibration errors of +-2 deg / +-1 cm);
- a different camera spacing.

Not corrected:
- **The pose model's own view-dependent error.** In oblique views the detected knee and ankle points slide along the
  leg (22 Nov: swing bends read low). This error depends on the viewing angle. The plane mapping cannot remove it;
  the model can only learn it from reference sessions recorded at several camera positions. Training augmentation
  does not simulate it.
- **Large view changes.** If a camera now looks at the leg from a very different angle (more than ~12-15 deg from
  every training position), the model is extrapolating: record a new reference session (iPad) and retrain.
- Leg motion out of the walking plane (the mapping is exact only for points in a plane parallel to it).
- A bad board calibration: the left-right axis is the average of the camera line and the board edge, so a board
  that does not face straight ahead, or one camera moved much further forward than the other, tilts the plane for
  both cameras (the calibration prints the angle between the two estimates; above 8 deg it says "check").
- A version-3 model (raw pixels) cannot use a recalibration at all; `recalibrate.py` says so.

**Limit of the evidence:** that the plane model really keeps its accuracy after a camera move is so far only shown on
synthetic data and on recorded keypoints moved by simulated camera motions (`scripts/train_angle_model.py
--compare`). Proof needs a reference session (Pi + iPad) recorded after the cameras were moved and recalibrated,
scored with the frozen model (`--load ... --test`).

## Later: automatic recalibration with ArUco tags (design note, not implemented)
Idea: ArUco tags fixed rigidly to the walker frame inside each camera's view (e.g. on the lower tubes, which both
cameras see), so the camera pose relative to the walker can be measured at every session start without a board.
What would be needed:
- 2-4 tags per camera, at least ~4-5 cm wide (a tag needs about 20+ pixels per side at 360x640 and 30-60 cm), spread
  over the view, ideally not all in one plane; matte print, glued so they cannot move.
- A one-time survey: one board calibration while the tags are visible gives each camera's pose relative to the
  walker planes and, by `solvePnP` on the tags (`cv2.aruco.ArucoDetector`, available on the Pi with OpenCV 5.0), each
  tag's position in the walker frame; store it in e.g. `config/walker_tags.json`.
- At session start: detect the tags in each camera (undistorted with the fisheye intrinsics), `solvePnP` -> camera
  pose in the walker frame -> new plane homographies with the same code as the board (`plane_view.plane_H`); accept
  only with a low reprojection error and when the tags agree with each other (a single tag that came loose would
  otherwise move the planes); log the change and fall back to the board procedure when the check fails.
- Validation as above: a reference session after a deliberate camera move, with automatic recalibration only.
