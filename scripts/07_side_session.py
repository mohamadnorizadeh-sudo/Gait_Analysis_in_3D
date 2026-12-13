#!/usr/bin/env python3
"""v3.0 live session with the two SIDE cameras (cam0 = left leg, cam1 = right leg); learned angle v3.3.1.

Pi screen: cam0 | cam1 with hip-knee-ankle drawn + live knee-angle graphs.
Web: same dashboard as before (http://<pi>:8080).  Records raw video, all keypoints and angles.

  python3 scripts/07_side_session.py --participant P01 --trial normal_walk [--out runs/side_session_X] [--markers] [--seconds 600]

v3.9.0: --participant/--trial go into the folder name, config.json (with the start in UTC and Qatar time), the knee CSV
name, a banner on the Pi window and the web page.

Stand still and straight for ~3 s in the first 10 s (sets 0 deg), then work as usual.

v3.8.0: a plane-rectified model (feature version 4) gets the board calibration (--planes); without complete planes it
is NOT used (the plane method is shown instead, never raw pixels). config.json records the model's feature version
and the calibration's time; a warning is printed (and shown in the status line) when the planes are missing or older
than the newest board capture in runs/stereo_calib (run scripts/recalibrate.py).
Stop with Ctrl+C / SIGTERM / q in the window (files are closed cleanly).
"""
import argparse, csv, json, os, signal, sys, time
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from gait3d.camera import ShmStereoSource
from gait3d.dashboard import BANNER_H, LiveData, WebDashboard, draw_banner, render_screen
from gait3d import session_id
from gait3d.side2d import JOINTS, PlaneMap, SideConfig, SideTracker

ap = argparse.ArgumentParser()
START_EPOCH = time.time()
ap.add_argument('--participant', default=session_id.DEFAULT_PARTICIPANT,
                help='v3.9.0: participant code such as P01 (not a name); [A-Za-z0-9_-], max 24 chars')
ap.add_argument('--trial', default=session_id.DEFAULT_TRIAL, help='v3.9.0: trial name, e.g. normal_walk')
ap.add_argument('--out', default=None, help='default: runs/side_session_<date>_<time>_<participant>_<trial>')
ap.add_argument('--hef', default='/usr/share/hailo-models/yolov8m_pose_h10.hef')
ap.add_argument('--planes', default='config/side_planes.json')
ap.add_argument('--markers', action='store_true', help='snap hip/knee/ankle to white tape markers')
ap.add_argument('--marker-joints', default='HKA')
ap.add_argument('--marker-radius', type=float, default=50.0)
ap.add_argument('--marker-vmin', type=int, default=200)
ap.add_argument('--marker-color', default='white', choices=['white', 'tan'])
ap.add_argument('--shank-seed', type=float, default=0.7, help='shin tape search start: fraction knee->ankle')
ap.add_argument('--source', default='L=cam0,R=cam1', help='which camera measures which leg')
ap.add_argument('--rot0', type=int, default=0)
ap.add_argument('--rot1', type=int, default=0)
ap.add_argument('--seconds', type=float, default=3600)
ap.add_argument('--web-port', type=int, default=8080)
ap.add_argument('--headless', action='store_true')
ap.add_argument('--no-video', action='store_true')
ap.add_argument('--knee-dir', default='~/gait_data/knee_angles',
                help='v3.5.0: per-session CSV (Qatar time, session time, left/right knee); "" = off')
ap.add_argument('--model', default='config/angle_model.pkl',
                help='v3.3.1 learned angle model from train_angle_model.py; shown when present, "" = off')
a = ap.parse_args()
a.participant = session_id.sanitize(a.participant, session_id.DEFAULT_PARTICIPANT)
a.trial = session_id.sanitize(a.trial, session_id.DEFAULT_TRIAL)
if a.out is None:
    a.out = os.path.join('runs', session_id.folder_name(START_EPOCH, a.participant, a.trial))

from gait3d.hailo_pose import HailoPoseEstimator
hp = HailoPoseEstimator(a.hef)
ROT = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
rot = lambda im, r: im if ROT[r % 360] is None else cv2.rotate(im, ROT[r % 360])
src_map = dict(kv.split('=') for kv in a.source.split(','))
planes = PlaneMap.load(a.planes)


def planes_check(path, calib_dir='runs/stereo_calib'):
    """v3.8.0: (file time, 'created' of the planes, warning or None). A board capture newer than the planes means a
    recalibration was started but not saved, or the planes were restored from an older backup."""
    if not os.path.exists(path):
        return None, None, 'NO PLANE CALIBRATION (%s missing): run scripts/recalibrate.py' % path
    mt = os.path.getmtime(path)
    created = sorted(set(str(v.get('created')) for v in planes.planes.values())) or None
    newest = 0.0
    for root, _, files in os.walk(calib_dir):
        for fn in files:
            newest = max(newest, os.path.getmtime(os.path.join(root, fn)))
    warn = None
    if not all(f'{c}:{s}' in planes.planes for c in ('cam0', 'cam1') for s in 'LR'):
        warn = 'PLANE CALIBRATION INCOMPLETE (%s): run scripts/recalibrate.py' % path
    elif newest > mt + 60:
        warn = 'PLANES OLDER THAN THE NEWEST BOARD CAPTURE (%s, planes %s): run scripts/recalibrate.py' % (
            time.strftime('%Y-%m-%d %H:%M', time.localtime(newest)),
            time.strftime('%Y-%m-%d %H:%M', time.localtime(mt)))
    return mt, created, warn


planes_time, planes_created, planes_warn = planes_check(a.planes)
if planes_warn:
    print('\n' + '!' * 78 + '\n[side] WARNING: ' + planes_warn + '\n' + '!' * 78 + '\n', flush=True)
tracker = SideTracker(planes, SideConfig(source=src_map, markers=a.markers, marker_joints=a.marker_joints,
                                             shank_seed=a.shank_seed,
                                             marker_radius_px=a.marker_radius, marker_v_min=a.marker_vmin,
                                             marker_color=a.marker_color))
model = None
if a.model and os.path.exists(a.model):
    from gait3d.angle_model import AngleModel
    try:
        model = AngleModel(a.model, planes=planes)       # v3.8.0: planes used by feature-version-4 models only
    except Exception as e:                                  # wrong feature version, missing planes, file parts, ...
        print('[side] angle model NOT used:', e, flush=True)
    if model is not None and model.view_warning:
        print('[side] WARNING:', model.view_warning, flush=True)
os.makedirs(a.out, exist_ok=True)
with open(os.path.join(a.out, 'config.json'), 'w') as f:
    json.dump({**session_id.session_meta(a.participant, a.trial, START_EPOCH),
               'save_video': not a.no_video, 'source': src_map, 'markers': a.markers, 'planes': sorted(planes.planes), 'started': time.ctime(),
               'model': (a.model + ' (' + model.kind + ')') if model else None,
               'model_feature_version': model.version if model else None,
               'planes_file': a.planes, 'planes_file_time': time.ctime(planes_time) if planes_time else None,
               'planes_created': planes_created, 'planes_warning': planes_warn,
               'model_view_warning': model.view_warning if model else None}, f)
live = LiveData()
live.csv_path = os.path.join(a.out, 'angles.csv')
live.session = {'participant': a.participant, 'trial': a.trial}
web = WebDashboard(live, a.web_port).start() if a.web_port else None
fcsv = open(live.csv_path, 'w', newline='')
w = csv.writer(fcsv)
w.writerow(['t', 'L_flexion', 'R_flexion', 'L_raw', 'R_raw', 'L_status', 'R_status', 'L_model', 'R_model'])
fkp = open(os.path.join(a.out, 'keypoints.jsonl'), 'w')
klog = None
if a.knee_dir:
    from gait3d.knee_log import KneeLog
    klog = KneeLog(os.path.expanduser(a.knee_dir), start_wall=START_EPOCH,
                  suffix=session_id.file_suffix(a.participant, a.trial))
    print('[side] knee CSV:', klog.path, flush=True)
vid = None
STOP = []
signal.signal(signal.SIGTERM, lambda *_: STOP.append(1))
signal.signal(signal.SIGINT, lambda *_: STOP.append(1))
pj = lambda ps: [{'xy': [[round(float(x), 1), round(float(y), 1)] for x, y in p.xy],
                  'c': [round(float(c), 3) for c in p.conf], 's': round(float(p.score), 3)} for p in ps]
COL = {'L': (255, 170, 0), 'R': (0, 140, 255)}
t_end, n, t_fps, fps = time.time() + a.seconds, 0, time.time(), 0.0
print('[side] planes:', sorted(planes.planes) or 'NONE (uncalibrated pixels)', '| markers' if a.markers else '',
      '| model: %s (%s)' % (a.model, model.kind) if model else '| model: none (plane method)', flush=True)
live.rec_start = rec_start = time.monotonic()
print('[side] participant %s | trial %s' % (a.participant, a.trial), flush=True)
try:
    with ShmStereoSource() as src:
        while time.time() < t_end and not STOP:
            t, i0, i1, _ = src.read()
            imgs = {'cam0': rot(i0, a.rot0), 'cam1': rot(i1, a.rot1)}
            raw = np.hstack([imgs['cam0'], imgs['cam1']])
            if not a.no_video:
                if vid is None:
                    vid = cv2.VideoWriter(os.path.join(a.out, 'raw.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10,
                                          (raw.shape[1], raw.shape[0]))
                vid.write(raw)
            people = {c: hp([im])[0] for c, im in imgs.items()}
            fkp.write(json.dumps({'t': round(t, 4), 'cam0': pj(people['cam0']), 'cam1': pj(people['cam1'])}) + '\n')
            out = tracker.process(t, people, imgs)
            ml = dict(zip('LR', model.push(people))) if model else {'L': None, 'R': None}
            w.writerow([f'{t:.4f}'] + [('' if out[s].flexion is None else f'{out[s].flexion:.1f}') for s in 'LR']
                       + [('' if out[s].raw is None else f'{out[s].raw:.1f}') for s in 'LR'] + [out[s].status for s in 'LR']
                       + [('' if ml[s] is None else f'{ml[s]:.1f}') for s in 'LR'])
            shown = ml if model else {s: out[s].flexion for s in 'LR'}
            if klog is not None:
                klog.write(t, shown['L'], shown['R'])
            vis = raw.copy()
            for s in 'LR':
                o, cam = out[s], src_map[s]
                if o.pts_px is None:
                    continue
                dx = 0 if cam == 'cam0' else imgs['cam0'].shape[1]
                p = [(int(x + dx), int(y)) for x, y in o.pts_px]
                cv2.line(vis, p[0], p[1], COL[s], 3)
                cv2.line(vis, p[1], p[2], COL[s], 3)
                for q in p:
                    cv2.circle(vis, q, 6, COL[s], -1)
                txt = '--' if shown[s] is None else f'{shown[s]:.0f}'
                cv2.putText(vis, f'{s} {txt}' + (' ML' if model else ''), (dx + 8, BANNER_H + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            COL[s], 2)
            rec_s = time.monotonic() - rec_start
            draw_banner(vis, session_id.banner_text(a.participant, a.trial, rec_s), tick=int(rec_s))
            n += 1
            if time.time() - t_fps > 2:
                fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()
            status = ('RECALIBRATE CAMERAS | ' if planes_warn else '') + \
                     ('stand still to set 0' if tracker.offset is None else 'tracking') + \
                     f" | L {out['L'].status} | R {out['R'].status}"
            live.push(t, {s: shown[s] for s in 'LR' if shown[s] is not None}, status, fps, vis)
            if not a.headless and os.environ.get('DISPLAY'):
                cv2.imshow('Gait - side cameras', render_screen(vis, live))
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break
finally:
    fcsv.close()
    fkp.close()
    if klog is not None:
        klog.close()
    if vid is not None:
        vid.release()
    hp.close()
    if web:
        web.stop()
    print('[side] saved', a.out, '| offset', tracker.offset, flush=True)
