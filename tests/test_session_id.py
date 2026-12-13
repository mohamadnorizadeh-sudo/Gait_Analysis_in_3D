import json
import os
import re
from datetime import datetime, timezone

import numpy as np

from gait3d import session_id as sid
from gait3d.dashboard import BANNER_H, LiveData, draw_banner, report_html
from gait3d.knee_log import KneeLog, QATAR, knee_file_name


def test_sanitize():
    assert sid.sanitize('P01', 'x') == 'P01'
    assert sid.sanitize('Ali Baba/../x', 'x') == 'Ali_Baba____x'
    assert sid.sanitize('aéb', 'x') == 'a_b'
    assert sid.sanitize('', 'unknown') == 'unknown' and sid.sanitize('   ', 't') == 't' and sid.sanitize(None, 't') == 't'
    assert sid.sanitize('x' * 40, 'f') == 'x' * 24
    assert sid.sanitize('a-b_c', 'f') == 'a-b_c'


def test_folder_name_and_old_prefix_parsing():
    ts = datetime(2026, 12, 13, 9, 50, 54).timestamp()
    n = sid.folder_name(ts, 'P01', 'normal walk')
    assert n == 'side_session_20261213_095054_P01_normal_walk'
    assert sid.folder_name(ts, '', '') == 'side_session_20261213_095054_unknown_trial'
    assert sid.parse_folder_name('runs/' + n) == ('20261213', '095054', 'P01_normal_walk')
    assert sid.parse_folder_name('runs/side_session_20261213_095054/') == ('20261213', '095054', None)   # old name
    assert sid.parse_folder_name('runs/session_20261213_095054') is None
    # what existing tools rely on: glob prefix and fixed-width date/time right after it
    assert n.startswith('side_session_') and re.match(r'side_session_\d{8}_\d{6}', n)
    assert sorted([n, 'side_session_20261213_095053']) [0] == 'side_session_20261213_095053'


def test_describe_prefers_config_then_name(tmp_path):
    d = tmp_path / 'side_session_20261213_095054_P_01_normal_walk'
    d.mkdir()
    assert 'from folder name' in sid.describe(str(d))
    (d / 'config.json').write_text(json.dumps(sid.session_meta('P_01', 'normal_walk', 0)))
    assert sid.describe(str(d)) == 'participant P_01 | trial normal_walk'
    old = tmp_path / 'side_session_20261101_000000'
    old.mkdir()
    assert 'not recorded' in sid.describe(str(old))


def test_config_fields():
    ts = datetime(2026, 12, 13, 6, 50, 54, tzinfo=timezone.utc).timestamp()
    m = sid.session_meta('P01', 'a b', ts)
    assert m['participant'] == 'P01' and m['trial'] == 'a_b'
    assert m['started_utc'] == '2026-12-13T06:50:54+00:00'
    assert m['started_qatar'] == '2026-12-13T09:50:54+03:00'
    assert datetime.fromisoformat(m['started_qatar']).astimezone(timezone.utc) == datetime.fromisoformat(m['started_utc'])


def test_knee_csv_name(tmp_path):
    start = datetime(2026, 11, 24, 12, 30, 5, tzinfo=QATAR)
    assert knee_file_name(start) == 'knee_angles_2026-11-24_12-30-05.csv'
    assert knee_file_name(start, 'P01_normal_walk') == 'knee_angles_2026-11-24_12-30-05_P01_normal_walk.csv'
    k = KneeLog(str(tmp_path), start_wall=start.timestamp(), suffix=sid.file_suffix('P01', 'normal_walk'))
    k.write(0.0, 10.0, None, wall=start.timestamp())
    k.close()
    assert os.path.basename(k.path) == 'knee_angles_2026-11-24_12-30-05_P01_normal_walk.csv'
    assert open(k.path).readline().strip() == 'actual_time_qatar,session_time_s,left_knee_deg,right_knee_deg'
    # gait_report --latest globs knee_angles_*.csv: old and new names both match and still sort by date first
    assert 'knee_angles_2026-11-24_12-30-05.csv' < os.path.basename(k.path) < 'knee_angles_2026-11-24_12-30-06.csv'


def test_banner_text():
    assert sid.format_elapsed(42) == '00:42' and sid.format_elapsed(3725) == '1:02:05'
    assert sid.banner_text('P01', 'normal_walk', 42) == 'P01 · normal_walk · REC 00:42'


def test_draw_banner_only_touches_top():
    img = np.full((480, 1280, 3), 120, np.uint8)
    ref = img.copy()
    out = draw_banner(img, 'P01 normal_walk REC 00:42')
    assert out is img
    assert (img[:BANNER_H] != ref[:BANNER_H]).any()
    assert (img[BANNER_H:] == ref[BANNER_H:]).all()
    assert (img[:BANNER_H, :, :].max() == 255)               # white text present
    tiny = np.zeros((20, 100, 3), np.uint8)
    draw_banner(tiny, 'x')                                    # frame shorter than the banner must not raise


def test_dashboard_carries_participant():
    d = LiveData()
    d.session = {'participant': 'P01', 'trial': 'walk'}
    d.push(0.0, {'L': 10.0}, 's', 1.0)
    assert d.live()['participant'] == 'P01' and d.live()['trial'] == 'walk' and d.live()['rec_s'] is None
    assert 'P01' in report_html(d.summary())
