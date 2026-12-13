#!/usr/bin/env python3
"""v3.8.0 - one-command board recalibration after a camera was knocked (about 2 minutes).

  python3 scripts/recalibrate.py                 # stop the side session, capture, check, compare, back up, save
  python3 scripts/recalibrate.py --dry-run       # everything except saving
  python3 scripts/recalibrate.py --images runs/stereo_calib/<stamp>/f*.png      # offline, from saved frames

Steps
  1. stops a running side session (scripts/stop_side_session.sh), so the Pi's CPU is free;
  2. runs scripts/stereo_sagittal_calib.py (the board maths lives there, not here) on a scratch copy of
     config/side_planes.json, with a countdown and per-frame progress (how many of N frames each camera found);
  3. requires the board in at least --min-both frames seen by BOTH cameras (nothing is changed otherwise);
  4. prints the new camera spacing and angles against the previous calibration (gait3d/plane_view.py);
  5. backs up config/side_planes.json and config/stereo_board.json to config/backups/<stamp>/ (checked byte for
     byte) and only then writes the new files. It never overwrites without a verified backup.
Hold the 9x6 board upright in front of the knees, facing straight ahead, fingers only on the white border, so that
both camera views show the whole pattern; keep still while it captures. See docs/camera_recalibration.md.
"""
import argparse
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, REPO)
from gait3d.plane_view import CAMS, PlaneFrames, PlanesMissing, plane_pose  # noqa: E402
from gait3d.side2d import PlaneMap  # noqa: E402

AUG_DEG = 12.0          # camera moves covered by the v4 training augmentation (train_angle_model.py AUG)


def geometry(pm):
    """{'spacing': cm, cam: {yaw, pitch, roll} deg} of a stereo-board calibration, or None. The camera centres are
    taken in the frame of the LEFT leg's plane, which both cameras share, so the spacing does not depend on where
    the board was held; angles are relative to the sagittal plane (yaw: off the forward direction towards the back,
    pitch: up +, roll: image x-axis tilt, up +)."""
    try:
        fr = PlaneFrames(pm)
    except PlanesMissing:
        return None
    out, C = {}, {}
    for cam in CAMS:
        Rp, tt = plane_pose(pm.cams[cam]['K'], pm.planes[f'{cam}:L']['H'])
        C[cam] = -Rp.T @ tt
        v = fr.view[f'{cam}:L']
        out[cam] = dict(yaw=v['yaw'], pitch=v['pitch'], roll=float(np.degrees(np.arcsin(np.clip(-Rp[0, 1], -1, 1)))),
                        off_side=v['off_side'])
    out['spacing'] = float(np.linalg.norm(C['cam0'] - C['cam1']))
    return out


def compare(old, new):
    """Lines describing new vs old geometry; and the largest angle change (deg)."""
    lines, worst = [], 0.0
    if new is None:
        return ['new calibration has no complete stereo-board planes'], np.inf
    if old is None:
        lines.append('no previous stereo-board calibration to compare with')
    sp = '  camera spacing        %6.1f cm' % new['spacing']
    if old:
        sp += '   (was %.1f, change %+.1f cm)' % (old['spacing'], new['spacing'] - old['spacing'])
    lines.append(sp)
    for cam in CAMS:
        for k, name in (('off_side', 'off a side view'), ('yaw', 'yaw'), ('pitch', 'pitch'), ('roll', 'roll')):
            ln = '  %s %-16s %6.1f deg' % (cam, name, new[cam][k])
            if old:
                d = new[cam][k] - old[cam][k]
                if k != 'off_side':
                    worst = max(worst, abs(d))
                ln += '   (was %.1f, change %+.1f)%s' % (old[cam][k], d, '   <-- large' if abs(d) > AUG_DEG else '')
            lines.append(ln)
    return lines, worst


def backup(paths, root):
    """Copy every existing path into root (created); verify byte for byte. Returns the copies; raises on failure."""
    os.makedirs(root, exist_ok=False)
    out = []
    for p in paths:
        if os.path.exists(p):
            q = os.path.join(root, os.path.basename(p))
            shutil.copy2(p, q)
            if not filecmp.cmp(p, q, shallow=False):
                raise OSError('backup of %s is not identical' % p)
            out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--planes', default='config/side_planes.json')
    ap.add_argument('--stereo', default='config/stereo_board.json')
    ap.add_argument('--frames', type=int, default=20, help='frames to capture (0.25 s apart)')
    ap.add_argument('--interval', type=float, default=0.25)
    ap.add_argument('--min-both', type=int, default=8, help='frames in which BOTH cameras must find the board')
    ap.add_argument('--countdown', type=int, default=5, help='seconds to get the board in place')
    ap.add_argument('--normal', choices=['mean', 'baseline', 'board'], default='mean')
    ap.add_argument('--images', nargs='+', help='offline: saved cam0|cam1 frames instead of capturing')
    ap.add_argument('--no-stop', action='store_true', help='do not stop a running side session')
    ap.add_argument('--dry-run', action='store_true', help='do everything except saving')
    ap.add_argument('--model', default='config/angle_model.pkl', help='checked against the new camera view')
    ap.add_argument('--measured-cm', type=float, help='tape-measured distance between the two lens centres (cm); the '
                    'calibration is refused when the board disagrees with it by more than --spacing-tol-cm')
    ap.add_argument('--spacing-tol-cm', type=float, default=3.0)
    a = ap.parse_args()
    os.chdir(REPO)                       # stereo_sagittal_calib.py writes runs/stereo_calib/ relative to here

    if not os.path.exists(a.planes):
        sys.exit('%s not found: it holds the camera intrinsics (K, D); run scripts/side_plane_calib.py once first'
                 % a.planes)
    old_pm = PlaneMap.load(a.planes)
    if not all(c in old_pm.cams for c in CAMS):
        sys.exit('%s has no intrinsics for cam0/cam1 (run scripts/side_plane_calib.py once first)' % a.planes)

    if not a.no_stop and not a.images:
        print('[1/5] stopping the side session (if running) ...', flush=True)
        subprocess.run(['bash', os.path.join('scripts', 'stop_side_session.sh')], check=False)
    tmp = tempfile.mkdtemp(prefix='recal_')
    tp, ts = os.path.join(tmp, 'side_planes.json'), os.path.join(tmp, 'stereo_board.json')
    shutil.copy2(a.planes, tp)
    cmd = [sys.executable, '-u', os.path.join('scripts', 'stereo_sagittal_calib.py'), '--out', tp, '--stereo-out', ts,
           '--normal', a.normal, '--save', '--frames', str(a.frames), '--interval', str(a.interval)]
    n = a.frames
    if a.images:
        cmd += ['--images', *a.images]
        n = len(a.images)
    else:
        print('[2/5] hold the board upright in front of the knees, facing straight ahead, both cameras must see the '
              'whole pattern; keep still for %.0f s once capture starts' % (a.frames * a.interval + 1), flush=True)
        for k in range(a.countdown, 0, -1):
            print('      capture in %d s ...' % k, flush=True)
            time.sleep(1)
        print('      CAPTURING - keep still', flush=True)
    found = {'cam0': 0, 'cam1': 0, 'both': 0}
    seen, log = 0, []
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log.append(line.rstrip())
        m = re.match(r'f(\d+)\s+(.*)', line)
        if m:
            seen += 1
            ok = {c: ('%s ok' % c) in m.group(2) for c in CAMS}
            for c in CAMS:
                found[c] += ok[c]
            found['both'] += all(ok.values())
            print('      frame %2d/%d: cam0 %-5s cam1 %-5s | found so far: cam0 %d, cam1 %d, both %d (need %d)' % (
                seen, n, 'found' if ok['cam0'] else '--', 'found' if ok['cam1'] else '--', found['cam0'],
                found['cam1'], found['both'], a.min_both), flush=True)
        elif line.startswith('captured'):
            print('      ' + line.strip() + ' - detecting the board ...', flush=True)
        elif re.match(r'(camera baseline|board left-right|cam[01]: views)', line):
            print('      ' + line.strip(), flush=True)
    p.wait()
    print('[3/5] board seen by cam0 in %d, cam1 in %d, BOTH in %d of %d frames (need %d)' % (
        found['cam0'], found['cam1'], found['both'], seen, a.min_both), flush=True)
    if found['both'] < a.min_both or p.returncode != 0 or not os.path.exists(ts):
        print('\n'.join('      | ' + ln for ln in log[-6:]))
        sys.exit('NOT SAVED: too few frames with the board in both cameras (or the calibration failed). Nothing was '
                 'changed. Check that the whole pattern is visible in both views, no finger on the squares, good '
                 'light, then run again.')

    # v3.8.1: the user's tape measure as an independent check of the board calibration (it sees spacing only, not tilt)
    board_cm = next((float(m.group(1)) for ln in log for m in [re.match(r'camera baseline ([\d.]+) cm', ln)] if m), None)
    if a.measured_cm is not None and board_cm is not None:
        d = board_cm - a.measured_cm
        print('      camera spacing: board %.1f cm, tape measure %.1f cm, difference %+.1f cm' % (board_cm, a.measured_cm, d))
        if abs(d) > a.spacing_tol_cm:
            sys.exit('NOT SAVED: the board calibration disagrees with the measured camera spacing by more than %g cm. '
                     'Nothing was changed. Hold the board more upright and facing the cameras, then run again.'
                     % a.spacing_tol_cm)
    new_pm = PlaneMap.load(tp)
    lines, worst = compare(geometry(old_pm), geometry(new_pm))
    print('[4/5] new calibration vs previous (%s):' % a.planes)
    print('\n'.join(lines))
    if worst > AUG_DEG:
        print('  WARNING: a camera turned by %.0f deg, more than the %g deg the plane model was trained to tolerate: '
              'angles may be biased; re-aim the camera closer to its old view or record a reference session and '
              'retrain (docs/camera_recalibration.md)' % (worst, AUG_DEG))
    if a.model and os.path.exists(a.model):
        try:
            from gait3d.angle_model import AngleModel
            m = AngleModel(a.model, planes=new_pm)
            if m.version != 4:
                print('  note: %s has feature version %s (raw pixels): it cannot use this calibration; only a '
                      'plane-rectified model (version 4) corrects for the camera move' % (a.model, m.version))
            elif m.view_warning:
                print('  WARNING: ' + m.view_warning)
            else:
                print('  %s (plane model): new camera view inside its trained range' % a.model)
        except Exception as e:  # noqa: BLE001
            print('  model check skipped: %s' % e)
    if a.dry_run:
        print('[5/5] dry run: NOT saved (new files left in %s)' % tmp)
        return
    stamp = time.strftime('%Y%m%d_%H%M%S')
    root = os.path.join(os.path.dirname(a.planes) or '.', 'backups', stamp)
    try:
        saved = backup([a.planes, a.stereo], root)
    except Exception as e:  # noqa: BLE001
        sys.exit('NOT SAVED: backup failed (%s); the old calibration is unchanged, new files in %s' % (e, tmp))
    shutil.copy(tp, a.planes)
    shutil.copy(ts, a.stereo)
    print('[5/5] saved %s and %s; previous files backed up to %s (%s)' % (a.planes, a.stereo, root,
                                                                          ', '.join(map(os.path.basename, saved))))
    json.dump(dict(time=stamp, board_cm=board_cm, measured_cm=a.measured_cm),
              open(os.path.join(os.path.dirname(a.planes) or '.', 'camera_spacing.json'), 'w'))
    print('      to undo: cp %s/* %s/' % (root, os.path.dirname(a.planes) or '.'))
    print('      restart the session: scripts/start_side_session.sh')


if __name__ == '__main__':
    main()
