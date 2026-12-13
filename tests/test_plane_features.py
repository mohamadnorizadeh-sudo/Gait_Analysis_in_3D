"""v3.8.0 plane-rectified angle-model features (FEATURE_VERSION 4): synthetic walker, no camera.

Walker frame as in scripts/check_stereo_sagittal_synth.py: X = user's left, Y = up, Z = forward (cm); cam0 on the
left post, cam1 on the right, both in front of the legs looking back. Planes are built exactly as
stereo_sagittal_calib.py builds them (normal cam0 -> cam1, v axis down, u = v x n, origin board centre -+ 10 cm).
"""
import json
import os
import pickle
import sys

import numpy as np
import pytest

from gait3d.angle_model import (OWN_FEATURE_VERSION, PLANE_FEATURE_VERSION, AngleModel, leg_features, own_features,
                                plane_features)
from gait3d.plane_view import (PlaneFrames, PlanesMissing, fisheye_distort, move_cameras, move_pixels, plane_H,
                               plane_pose, rot)
from gait3d.side2d import PlaneMap

K = np.array([[260.0, 0, 180], [0, 260.0, 320], [0, 0, 1]])
D = np.array([0.03, -0.01, 0.004, -0.001])
UP = np.array([0, 1.0, 0])
N = np.array([-1.0, 0, 0])                  # cam0 (left, +X) -> cam1 (right, -X)
BOARD = np.array([0, 52.0, 14])             # board centre: knee height, in front of the knees
LEG_X = {'L': 10.0, 'R': -10.0}             # the knee planes (= the calibration planes)


def look(C, target, roll_deg=0.0):
    z = target - C
    z /= np.linalg.norm(z)
    y = -UP - (-UP @ z) * z
    y /= np.linalg.norm(y)
    R = np.vstack([np.cross(y, z), y, z])
    if roll_deg:
        c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R
    return R, -R @ C                         # world -> camera


def walker(dC0=(0, 0, 0), dC1=(0, 0, 0), aim=(0, 0, 0, 0), roll=(0, 0)):
    return {'cam0': look(np.array([32.0, 65, 45]) + dC0, np.array([6.0 + aim[0], 50 + aim[1], 0]), roll[0]),
            'cam1': look(np.array([-32.0, 65, 45]) + dC1, np.array([-6.0 + aim[2], 50 + aim[3], 0]), roll[1])}


def planes_for(cams):
    """PlaneMap of a perfect stereo-board calibration of these camera poses."""
    e2 = -UP
    e1 = np.cross(e2, N)
    pm = PlaneMap(cams={c: {'K': K, 'D': D.reshape(4, 1)} for c in cams})
    for cam, (R, t) in cams.items():
        for leg, sgn in (('L', -1), ('R', 1)):
            p0 = BOARD + sgn * 10.0 * N
            pm.planes[f'{cam}:{leg}'] = {'H': plane_H(K, R @ np.column_stack([e1, e2, N]), R @ p0 + t),
                                         'method': 'stereo-mean', 'created': '2026-11-22 12:30'}
    return pm


def project(cams, X3):
    """(M, 3) world points -> {cam: (M, 2) distorted pixels}."""
    out = {}
    for cam, (R, t) in cams.items():
        Xc = X3 @ R.T + t
        und = (np.column_stack([Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2], np.ones(len(Xc))]) @ K.T)[:, :2]
        out[cam] = fisheye_distort(und, K, D)[0]
    return out


def gait(n=60, seed=0):
    """(n, 2 legs, 3 joints, 3) world points of a walking-like leg motion, each leg in its own sagittal plane."""
    rng = np.random.default_rng(seed)
    ph = np.linspace(0, 4 * np.pi, n)
    out = np.zeros((n, 2, 3, 3))
    for j, leg in enumerate('LR'):
        th = np.radians(15 * np.sin(ph + j * np.pi) + rng.normal(0, 1, n))
        kf = np.radians(30 + 28 * np.sin(ph + j * np.pi + 1.0))
        hip = np.column_stack([np.full(n, LEG_X[leg]), np.full(n, 90.0), 2 * np.sin(ph)])
        knee = hip + 42 * np.column_stack([np.zeros(n), -np.cos(th), np.sin(th)])
        ank = knee + 40 * np.column_stack([np.zeros(n), -np.cos(th - kf), np.sin(th - kf)])
        out[:, j] = np.stack([hip, knee, ank], 1)
    return out


def keypoints(cams, G, conf=0.9):
    """(n, 2 cams, 17, 3) pixel keypoints like angle_model.frame_points."""
    P = np.full((len(G), 2, 17, 3), np.nan)
    for j, ix in enumerate(((11, 13, 15), (12, 14, 16))):
        px = project(cams, G[:, j].reshape(-1, 3))
        for ci, cam in enumerate(('cam0', 'cam1')):
            P[:, ci, list(ix), :2] = px[cam].reshape(len(G), 3, 2)
            P[:, ci, list(ix), 2] = conf
    return P


def in_image(P):
    xy = P[:, :, 11:17, :2]
    return np.all(np.isfinite(xy)) and xy[..., 0].min() > 0 and xy[..., 0].max() < 359 and xy[..., 1].min() > 0 \
        and xy[..., 1].max() < 639


def random_walker(rng):
    """A knocked walker: each camera moved up to +-8 cm and re-aimed (yaw/pitch via the aim point, plus roll)."""
    return walker(rng.uniform(-8, 8, 3), rng.uniform(-8, 8, 3), rng.uniform(-10, 10, 4), rng.uniform(-8, 8, 2))


def test_canonical_frame_is_forward_and_up():
    cams = walker()
    fr = PlaneFrames(planes_for(cams))
    G = gait(5)
    R = fr.rectify(keypoints(cams, G))
    for ci in range(2):
        for j, ix in enumerate(((11, 13, 15), (12, 14, 16))):
            hip, knee = R[:, ci, ix[0], :2], R[:, ci, ix[1], :2]
            assert np.all(hip[:, 1] > knee[:, 1])                            # y up: hip above knee
            fwd = knee[:, 0] - hip[:, 0]                                     # x forward = world +Z
            assert np.allclose(fwd, G[:, j, 1, 2] - G[:, j, 0, 2], atol=1e-6)
    for k, v in fr.view.items():                                             # cameras look back and down
        assert 20 < v['yaw'] < 75 and -40 < v['pitch'] < 0, (k, v)


@pytest.mark.parametrize('seed', range(8))
def test_rectified_features_invariant_to_camera_moves(seed):
    """(a) points on the planes: v4 geometric features unchanged after a camera move + matching recalibration."""
    rng = np.random.default_rng(seed)
    G = gait(40, seed)
    P0 = keypoints(walker(), G)
    X0 = [plane_features(P0, j, PlaneFrames(planes_for(walker()))) for j in range(2)]
    while True:
        cams = random_walker(rng)
        P1 = keypoints(cams, G)
        if in_image(P1):
            break
    X1 = [plane_features(P1, j, PlaneFrames(planes_for(cams))) for j in range(2)]
    for j in range(2):
        assert np.max(np.abs(X1[j][:, :66] - X0[j][:, :66])) < 1e-6
        assert np.all(X1[j][:, 10] == 1.0) and np.all(X1[j][:, 21] == 1.0)    # seen flags (frame k, both cams)


@pytest.mark.parametrize('seed', range(4))
def test_v3_features_change_with_camera_moves(seed):
    """(b) sanity: the raw-pixel v3 features of the same walking do change."""
    rng = np.random.default_rng(seed)
    G = gait(40, seed)
    P0 = keypoints(walker(), G)
    while True:
        P1 = keypoints(random_walker(rng), G)
        if in_image(P1):
            break
    d = max(np.max(np.abs(own_features(P1, j) - own_features(P0, j))) for j in range(2))
    assert d > 0.02


def test_move_pixels_matches_moved_camera():
    """plane_view.move_cameras + move_pixels reproduce an independently moved camera for points on the planes."""
    cams, G = walker(), gait(20)
    pm, P0 = planes_for(cams), keypoints(cams, G)
    dR, dt = rot(yaw=7.0, pitch=-4.0, roll=3.0), np.array([2.0, -3.0, 3.75])
    moved = move_cameras(pm, {'cam0': (dR, dt)})
    P1 = move_pixels(P0, pm, moved)
    # the same motion applied to cam0 in world coordinates: plane axes u, v, n are (e1, e2, N) in the world
    E = np.column_stack([np.cross(-UP, N), -UP, N])
    R, t = cams['cam0']
    C = -R.T @ t
    Rw = E @ dR @ E.T
    R2 = R @ Rw.T
    cams2 = dict(cams, cam0=(R2, -R2 @ (C + E @ dt)))
    assert np.allclose(P1[:, 0, 11:17], keypoints(cams2, G)[:, 0, 11:17], atol=1e-6, equal_nan=True)
    assert np.allclose(P1[:, 1], P0[:, 1], equal_nan=True)                    # cam1 untouched
    for key in ('cam0:L', 'cam0:R'):
        assert np.allclose(moved.planes[key]['H'] / moved.planes[key]['H'][2, 2],
                           planes_for(cams2).planes[key]['H'], atol=1e-6)
    out = move_pixels(P0, pm, move_cameras(pm, {'cam0': (rot(yaw=80.0), np.zeros(3))}))
    assert np.all(out[:, 0, 11:17, 2] == 0) and np.all(np.isnan(out[:, 0, 11:17, :2]))   # left the image


def test_plane_pose_roundtrip():
    cams = walker()
    pm = planes_for(cams)
    for key, e in pm.planes.items():
        Rp, tt = plane_pose(K, e['H'])
        assert np.allclose(Rp.T @ Rp, np.eye(3), atol=1e-9)
        assert np.allclose(plane_H(K, Rp, tt), e['H'] / e['H'][2, 2], atol=1e-9)


def _model(tmp_path, version=PLANE_FEATURE_VERSION, nfeat=74):
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(0)
    ms = [Ridge().fit(rng.normal(size=(50, nfeat)), rng.normal(30, 5, 50)) for _ in range(2)]
    rj = {'coef': [m.coef_.tolist() for m in ms], 'intercept': [float(m.intercept_) for m in ms]}
    p = str(tmp_path / ('m%d.pkl' % version))
    with open(p, 'wb') as fh:
        pickle.dump({'feature_version': version, 'gbm': ms, 'ridge': rj,
                     'views': {'cam0:L': [40, 50, -30, -20]}}, fh)
    with open(p.replace('.pkl', '_ridge.json'), 'w') as fh:
        json.dump({'feature_version': version, **rj}, fh)
    return p


def test_v4_model_save_load_and_missing_planes(tmp_path):
    """(c) a version-4 model needs the planes and never falls back to raw pixels."""
    p = _model(tmp_path)
    cams = walker()
    pm = planes_for(cams)
    with pytest.raises(PlanesMissing):
        AngleModel(p)                                                         # no planes given
    with pytest.raises(PlanesMissing):
        AngleModel(p, planes=str(tmp_path / 'nonexistent.json'))             # file missing -> empty PlaneMap
    part = PlaneMap(pm.cams, {k: v for k, v in pm.planes.items() if k != 'cam1:R'})
    with pytest.raises(PlanesMissing):
        AngleModel(p, planes=part)
    single = PlaneMap(pm.cams, {k: dict(v, method='board') for k, v in pm.planes.items()})
    with pytest.raises(PlanesMissing):
        AngleModel(p, planes=single)                                          # single-leg board planes
    with pytest.raises(PlanesMissing):
        leg_features(keypoints(cams, gait(3)), PLANE_FEATURE_VERSION)
    pm.save(str(tmp_path / 'sp.json'))
    m = AngleModel(p, planes=str(tmp_path / 'sp.json'))
    assert m.version == PLANE_FEATURE_VERSION and m.kind in ('ridge', 'gbm')
    P = keypoints(cams, gait(10))
    Y = m.predict_sequence(P)
    assert Y.shape == (10, 2) and np.all(np.isfinite(Y))
    people = {c: [{'xy': np.nan_to_num(P[-1, ci, :, :2]).tolist(), 'c': np.nan_to_num(P[-1, ci, :, 2]).tolist(),
                   's': 0.9}] for ci, c in enumerate(('cam0', 'cam1'))}
    y = [m.push(people) for _ in range(3)][-1]
    assert all(v is not None for v in y)
    assert m.view_warning is None or 'outside' in m.view_warning
    # v3 models are unchanged: no planes needed, planes ignored
    p3 = _model(tmp_path, OWN_FEATURE_VERSION, 66)
    assert AngleModel(p3).frames is None and AngleModel(p3, planes=pm).frames is None


def test_view_warning_when_outside_trained_range(tmp_path):
    p = _model(tmp_path)
    m = AngleModel(p, planes=planes_for(walker()))
    v = m.frames.view['cam0:L']
    assert (m.view_warning is not None) == (not 25 <= v['yaw'] <= 65)


@pytest.fixture
def train_mod():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
    import train_angle_model
    return train_angle_model


def test_augmentation_keeps_labels_and_shapes(train_mod):
    """(d) augmented copies: same rows and labels, same feature shape, only visibility may drop."""
    cams = walker()
    G = gait(80)
    P = keypoints(cams, G)
    fr = PlaneFrames(planes_for(cams))
    n = len(P)
    Y = np.column_stack([np.linspace(0, 60, n), np.linspace(5, 55, n)])
    s = dict(P=P, pm=fr.pm, frames=fr, Xs=leg_features(P, PLANE_FEATURE_VERSION, fr), V=np.ones((n, 2), bool),
             Yt=Y.copy(), grp=np.r_[np.zeros(n // 2, int), -np.ones(n - n // 2, int)])
    s['aug'] = train_mod.augment_session(s, 3, np.random.default_rng(0))
    assert len(s['aug']) == 3
    for c in s['aug']:
        assert [x.shape for x in c['Xs']] == [x.shape for x in s['Xs']] == [(n, 74)] * 2
        assert c['V'].shape == (n, 2)
    class A:
        all_frames = False
    X0, Y0 = train_mod.train_rows(s, A())
    Xa, Ya = train_mod.train_rows(s, A(), use_aug=True)
    m = s['grp'] >= 0
    assert Ya.shape == (4 * m.sum(), 2) and [x.shape[0] for x in Xa] == [4 * m.sum()] * 2
    for k in range(4):
        blk = Ya[k * m.sum():(k + 1) * m.sum()]
        ok = ~np.isnan(blk)
        assert np.array_equal(blk[ok], Y[m][ok])                              # labels untouched
    assert np.array_equal(Y, s['Yt'])
    # copies differ from the original (calibration error), but not wildly (rectification still works)
    d = np.nanmedian(np.abs(s['aug'][0]['Xs'][0][:, 7] - s['Xs'][0][:, 7]))   # in-plane flexion, cam0, frame k
    assert 0 < d < 10


def test_calibration_error_terms_do_what_the_docs_say():
    """Board held elsewhere along the normal: only the cm scale (log length) changes. Board tilted: an in-plane
    rotation, the same for both cameras (angles, lengths and ratios unchanged)."""
    from gait3d.plane_view import calibration_error
    cams = walker()
    pm, P = planes_for(cams), keypoints(cams, gait(30))
    X0 = plane_features(P, 0, PlaneFrames(pm))
    X1 = plane_features(P, 0, PlaneFrames(calibration_error(pm, np.random.default_rng(1), 0, 0, board_cm=5.0)))
    scale_cols = [8, 19]                                                     # log length, cam0 / cam1 (frame k)
    keep = [c for c in range(22) if c not in scale_cols]
    assert np.allclose(X1[:, keep], X0[:, keep], atol=1e-9) and not np.allclose(X1[:, scale_cols], X0[:, scale_cols])
    X2 = plane_features(P, 0, PlaneFrames(calibration_error(pm, np.random.default_rng(2), 0, 0, tilt_deg=5.0)))
    assert np.allclose(X2[:, [7, 8, 9, 18, 19, 20]], X0[:, [7, 8, 9, 18, 19, 20]], atol=1e-9)
    a0 = np.arctan2(X0[:, 1], X0[:, 0])                                     # hip -> knee direction, cam0
    a2 = np.arctan2(X2[:, 1], X2[:, 0])
    b0, b2 = np.arctan2(X0[:, 12], X0[:, 11]), np.arctan2(X2[:, 12], X2[:, 11])
    d = np.degrees(a2 - a0)
    assert 0 < abs(d[0]) <= 5 and np.allclose(d, d[0]) and np.allclose(np.degrees(b2 - b0), d[0])
