"""Camera-pose geometry for the plane-rectified angle model (v3.8.0).

Why: the v3 angle-model features are raw image pixels, so they encode where each camera sits on the walker. After a
camera is knocked (seen 13 Dec: spacing 92.5 -> 85 cm, yaw changes of 4-12 deg) the model reads biased angles. The
board calibration (scripts/stereo_sagittal_calib.py) measures each camera's pose relative to the walker's sagittal
planes; mapping the keypoints into those planes before computing features removes the camera pose from them, so a
~2 minute board calibration is enough after a knock (FEATURE_VERSION 4, gait3d/angle_model.py).

Plane convention (as written by stereo_sagittal_calib.py, method "stereo-*"): each planes entry "camX:L|R" holds H,
undistorted pixels -> plane coordinates (u, v) in cm, with
  n  = sagittal-plane normal = the walker's left-right axis, oriented cam0 -> cam1;
  e2 = v axis = DOWN (the board's edge nearest image-up, made perpendicular to n);
  e1 = u axis = e2 x n (forward or backward, depending on which side cam0 is mounted);
  origin = board centre +- leg_offset_cm * n (L: -, R: +); all four planes have the same axes.
Canonical frame used by the features (this module): x = FORWARD (towards the walker, i.e. towards the cameras),
y = UP, in cm on that plane. The forward sign is not assumed: it is taken from the calibration itself (both cameras
sit in front of the board, so the camera centres have a positive forward coordinate). The same frame is used for
both legs and both cameras. The in-plane origin is arbitrary (features are taken relative to the hip).

Scale: the plane is a virtual plane parallel to the knee's plane (leg_offset_cm from the board centre), not the leg
itself. Central projection between parallel planes is a uniform scaling about the foot of the camera's
perpendicular, so angles and length RATIOS of a leg moving in any plane parallel to it are exact, but absolute
lengths in cm are only approximate (they scale with where the board was held).
"""
import copy

import numpy as np

CAMS = ('cam0', 'cam1')
SIDES = ('L', 'R')
LEG_IDX = {'L': (11, 13, 15), 'R': (12, 14, 16)}


class PlanesMissing(ValueError):
    """A plane-rectified (FEATURE_VERSION 4) model cannot run: the board calibration is missing or incomplete."""


def _fisheye_table(D):
    k = np.asarray(D, float).ravel()
    th = np.linspace(0.0, 1.55, 3101)
    f = th * (1 + k[0] * th ** 2 + k[1] * th ** 4 + k[2] * th ** 6 + k[3] * th ** 8)
    bad = np.nonzero(np.diff(f) <= 0)[0]
    return th[:int(bad[0]) + 1] if len(bad) else th


def fisheye_distort(und, K, D):
    """Undistorted pixels (same K) -> (distorted pixels, ok). Forward OpenCV fisheye model; ok = False beyond the
    turning point of theta_d(theta) (where fisheye_normalize clamps, see side2d v3.2.3), i.e. outside the usable
    field of view."""
    und = np.asarray(und, float).reshape(-1, 2)
    K = np.asarray(K, float)
    k = np.asarray(D, float).ravel()
    y = (und[:, 1] - K[1, 2]) / K[1, 1]
    x = (und[:, 0] - K[0, 2] - K[0, 1] * y) / K[0, 0]
    r = np.hypot(x, y)
    t = np.arctan(r)
    td = t * (1 + k[0] * t ** 2 + k[1] * t ** 4 + k[2] * t ** 6 + k[3] * t ** 8)
    s = np.where(r > 1e-12, td / np.maximum(r, 1e-12), 1.0)
    xd, yd = x * s, y * s
    ok = t <= _fisheye_table(D)[-1]
    return np.column_stack([K[0, 0] * xd + K[0, 1] * yd + K[0, 2], K[1, 1] * yd + K[1, 2]]), ok


def plane_pose(K, H):
    """(Rp, tt): the plane's axes (columns u, v, n) and origin in the camera frame (cm), from H (undistorted px ->
    plane cm) and K. inv(H) = s K [r1 r2 t] for an unknown scale s, fixed by |r1| = 1 and the plane in front."""
    M = np.linalg.inv(np.asarray(K, float)) @ np.linalg.inv(np.asarray(H, float))
    M = M / np.sqrt(np.linalg.norm(M[:, 0]) * np.linalg.norm(M[:, 1]))
    if M[2, 2] < 0:
        M = -M
    r1, r2 = M[:, 0] / np.linalg.norm(M[:, 0]), M[:, 1]
    r2 = r2 - (r2 @ r1) * r1                              # nearest orthonormal pair (calibration noise)
    r2 /= np.linalg.norm(r2)
    return np.column_stack([r1, r2, np.cross(r1, r2)]), M[:, 2].copy()


def plane_H(K, Rp, tt):
    """Homography undistorted px -> plane cm for a plane with axes Rp and origin tt in the camera frame."""
    Hm = np.linalg.inv(np.asarray(K, float) @ np.column_stack([Rp[:, 0], Rp[:, 1], tt]))
    return Hm / Hm[2, 2]


def rot(yaw=0.0, pitch=0.0, roll=0.0):
    """Rotation in PLANE axes (u, v, n), degrees: yaw about the vertical (v), pitch about the left-right axis (n),
    roll about the forward axis (u)."""
    def ax(i, a):
        a = np.radians(a)
        c, s = np.cos(a), np.sin(a)
        j, k = [x for x in range(3) if x != i]
        R = np.eye(3)
        R[j, j], R[j, k], R[k, j], R[k, k] = c, -s, s, c
        return R
    return ax(1, yaw) @ ax(2, pitch) @ ax(0, roll)


def require_planes(pm):
    """Raise PlanesMissing unless pm has intrinsics for both cameras and all four stereo-board planes."""
    miss = [c for c in CAMS if c not in pm.cams] + [f'{c}:{s}' for c in CAMS for s in SIDES
                                                    if f'{c}:{s}' not in pm.planes]
    if miss:
        raise PlanesMissing('plane-rectified angle model needs the board calibration (config/side_planes.json from '
                            'scripts/stereo_sagittal_calib.py --save, or scripts/recalibrate.py); missing: '
                            + ', '.join(miss))
    old = [k for k in (f'{c}:{s}' for c in CAMS for s in SIDES)
           if not str(pm.planes[k].get('method', 'stereo')).startswith('stereo')]
    if old:
        raise PlanesMissing('planes %s come from the single-leg board (side_plane_calib.py): their axes have no fixed '
                            'up/forward direction. Run scripts/recalibrate.py (two-camera board) first.' % old)


class PlaneFrames:
    """Rectification of each camera's leg keypoints into the canonical sagittal frame, plus view descriptors."""

    def __init__(self, pm):
        require_planes(pm)
        self.pm = pm
        self.pose = {k: plane_pose(pm.cams[k[:4]]['K'], pm.planes[k]['H'])
                     for k in (f'{c}:{s}' for c in CAMS for s in SIDES)}
        # forward sign: the camera centres lie in front of the board (positive forward coordinate)
        fwd = [float(-(Rp.T @ tt)[0]) for Rp, tt in self.pose.values()]
        if not (all(f > 0 for f in fwd) or all(f < 0 for f in fwd)):
            raise PlanesMissing('planes disagree on which way is forward (camera u-positions %s): recalibrate'
                                % np.round(fwd, 1).tolist())
        self.sign = 1.0 if fwd[0] > 0 else -1.0
        self.view = {}
        for k, (Rp, tt) in self.pose.items():
            C = -Rp.T @ tt                                # camera centre in plane coordinates (u, v, n)
            d = Rp[2, :]                                   # optical axis in plane coordinates
            fwd_, up_ = self.sign * d[0], -d[1]
            self.view[k] = dict(yaw=float(np.degrees(np.arctan2(-fwd_, abs(d[2])))),     # + = looks backward
                                pitch=float(np.degrees(np.arcsin(np.clip(up_, -1, 1)))),  # + = looks up
                                off_side=float(np.degrees(np.arccos(min(1.0, abs(d[2]))))),
                                foot=np.array([self.sign * C[0], -C[1]]),               # canonical cm
                                dist=float(abs(C[2])))

    def to_canonical(self, cam, side, pts):
        q = self.pm.to_plane(cam, side, pts)
        return np.column_stack([self.sign * q[:, 0], -q[:, 1]])

    def rectify(self, P):
        """(N, 2, 17, 3) image pixels -> same shape, leg points 11-16 in canonical plane cm (each leg through its
        own plane, per camera); confidences kept; all other points NaN."""
        P = np.asarray(P, float)
        out = np.full(P.shape, np.nan)
        out[..., 2] = P[..., 2]
        for ci, cam in enumerate(CAMS):
            for side in SIDES:
                ix = list(LEG_IDX[side])
                xy = P[:, ci, ix, :2].reshape(-1, 2)
                ok = np.all(np.isfinite(xy), 1)
                q = np.full(xy.shape, np.nan)
                if ok.any():
                    q[ok] = self.to_canonical(cam, side, xy[ok])
                out[:, ci, ix, :2] = q.reshape(len(P), 3, 2)
        return out

    def summary(self):
        return {k: {kk: (round(v, 2) if isinstance(v, float) else np.round(v, 1).tolist()) for kk, v in d.items()}
                for k, d in self.view.items()}


def move_cameras(pm, motions):
    """Copy of PlaneMap pm with the planes each camera would get after it moved: motions = {cam: (dR, dt)}, dR a
    rotation about the camera centre and dt (cm) a translation, both in plane axes (u, v, n; see rot()). The planes
    themselves (the walker) stay where they are. Used both for a real camera knock and, applied to the planes only,
    for a board-calibration error. Requires the four planes of a camera to share axes (stereo board planes)."""
    out = copy.copy(pm)
    out.planes = {k: dict(v) for k, v in pm.planes.items()}
    for cam, (dR, dt) in motions.items():
        K = pm.cams[cam]['K']
        for side in SIDES:
            key = f'{cam}:{side}'
            Rp, tt = plane_pose(K, pm.planes[key]['H'])
            C = -Rp.T @ tt
            Rn = Rp @ np.asarray(dR, float).T
            out.planes[key]['H'] = plane_H(K, Rn, -Rn @ (C + np.asarray(dt, float)))
    return out


def move_pixels(P, pm, pm_moved, image_size=None):
    """Image keypoints (N, 2, 17, 3) as the moved cameras of pm_moved (move_cameras) would see them.

    Each leg's points are lifted onto that leg's plane in pm (undistort + H), then projected into the moved camera
    (plane pose from pm_moved) and re-distorted with the fisheye model.
    EXACT for points on the plane, and for the ROTATION part of the motion exact for any point (a pure rotation
    about the camera centre maps undistorted pixels by a depth-independent homography). APPROXIMATE for the
    translation part: real keypoints are not on the plane (the leg is beside it, and the knee leaves the plane in
    swing), so their parallax is not exactly that of the plane. NOT simulated at all: the pose detector's own
    view-dependent bias (keypoints that slide along the leg in oblique views), occlusion, image noise.
    Points that leave the image or the lens' usable field of view get confidence 0 (and NaN coordinates)."""
    P = np.asarray(P, float)
    W, Hh = image_size or pm.image_size
    out = P.copy()
    for ci, cam in enumerate(CAMS):
        K, D = pm.cams[cam]['K'], pm.cams[cam]['D']
        for side in SIDES:
            ix = list(LEG_IDX[side])
            xy = P[:, ci, ix, :2].reshape(-1, 2)
            fin = np.all(np.isfinite(xy), 1)
            q = np.full(xy.shape, np.nan)
            if fin.any():
                q[fin] = pm.to_plane(cam, side, xy[fin])
            Rn, tn = plane_pose(K, pm_moved.planes[f'{cam}:{side}']['H'])
            X = q @ Rn[:, :2].T + tn
            with np.errstate(invalid='ignore', divide='ignore'):
                und = (np.column_stack([X[:, :2] / X[:, 2:3], np.ones(len(X))]) @ np.asarray(K).T)[:, :2]
            front = fin & (X[:, 2] > 1e-6)
            px = np.full(xy.shape, np.nan)
            ok = np.zeros(len(xy), bool)
            if front.any():
                px[front], ok[front] = fisheye_distort(und[front], K, D)
            ok &= (px[:, 0] >= 0) & (px[:, 0] <= W - 1) & (px[:, 1] >= 0) & (px[:, 1] <= Hh - 1)
            px[~ok] = np.nan
            c = P[:, ci, ix, 2].reshape(-1).copy()
            c[~ok & fin] = 0.0
            out[:, ci, ix, :2] = px.reshape(len(P), 3, 2)
            out[:, ci, ix, 2] = c.reshape(len(P), 3)
    return out


def random_motion(rng, max_deg, max_cm):
    """(dR, dt) uniform in +-max_deg (yaw, pitch, roll) and +-max_cm (each axis)."""
    return rot(*rng.uniform(-max_deg, max_deg, 3)), rng.uniform(-max_cm, max_cm, 3)


def calibration_error(pm, rng, max_deg=2.0, max_cm=1.0, board_cm=0.0, tilt_deg=0.0):
    """PlaneMap with a simulated imperfect board calibration: each camera's believed pose off by +-max_deg and
    +-max_cm; (board_cm) both cameras' planes shifted together along their normal, as if the board had been held
    at another distance from the knees (changes only the cm scale, see module note); (tilt_deg) the board tilted
    forward/back, which turns the canonical "up" in the plane for both cameras alike (an in-plane rotation: a rotation
    about an axis perpendicular to the plane maps the plane onto itself)."""
    shift = rng.uniform(-board_cm, board_cm) if board_cm else 0.0
    tilt = rot(pitch=rng.uniform(-tilt_deg, tilt_deg)) if tilt_deg else np.eye(3)
    mot = {}
    for cam in CAMS:
        dR, dt = random_motion(rng, max_deg, max_cm)
        mot[cam] = (tilt @ dR, dt + np.array([0.0, 0.0, -shift]))
    return move_cameras(pm, mot)
