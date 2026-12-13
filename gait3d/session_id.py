"""Participant ID and trial name for a recording (v3.9.0): pure helpers, no camera or display needed.

Folder: runs/side_session_YYYYmmdd_HHMMSS_<participant>_<trial>.  The `side_session_<date>_<time>` prefix stays first,
so tools that glob `side_session_*` or read the first 20 characters keep working.  Participant and trial may contain
underscores, so the folder name alone cannot always be split back into the two; config.json is authoritative.

Shell use (scripts/start_side_session.sh):
    python3 -m gait3d.session_id sanitize VALUE FALLBACK
    python3 -m gait3d.session_id describe runs/side_session_...
"""
import json
import os
import re
import sys
from datetime import datetime, timezone

from gait3d.knee_log import QATAR

DEFAULT_PARTICIPANT = 'unknown'
DEFAULT_TRIAL = 'trial'
MAX_LEN = 24
PREFIX = 'side_session'
_NAME_RE = re.compile(r'^side_session_(\d{8})_(\d{6})(?:_(.*))?$')


def sanitize(value, fallback, max_len=MAX_LEN):
    """Keep [A-Za-z0-9_-], every other character -> '_', cut to max_len; empty/blank -> fallback."""
    v = '' if value is None else str(value).strip()
    v = re.sub(r'[^A-Za-z0-9_-]', '_', v)[:max_len]
    return v if v else fallback


def folder_name(start_epoch, participant, trial, tz=None):
    """side_session_YYYYmmdd_HHMMSS_<participant>_<trial> (local time of the Pi, like the old name)."""
    p, t = sanitize(participant, DEFAULT_PARTICIPANT), sanitize(trial, DEFAULT_TRIAL)
    stamp = datetime.fromtimestamp(start_epoch, tz).strftime('%Y%m%d_%H%M%S')
    return '%s_%s_%s_%s' % (PREFIX, stamp, p, t)


def file_suffix(participant, trial):
    return '%s_%s' % (sanitize(participant, DEFAULT_PARTICIPANT), sanitize(trial, DEFAULT_TRIAL))


def parse_folder_name(path):
    """-> (date 'YYYYmmdd', time 'HHMMSS', suffix or None) from an old or new folder name; None if not a session."""
    m = _NAME_RE.match(os.path.basename(os.path.normpath(path)))
    return (m.group(1), m.group(2), m.group(3) or None) if m else None


def session_meta(participant, trial, start_epoch):
    """The fields written to config.json."""
    return {'participant': sanitize(participant, DEFAULT_PARTICIPANT), 'trial': sanitize(trial, DEFAULT_TRIAL),
            'started_utc': datetime.fromtimestamp(start_epoch, timezone.utc).isoformat(timespec='seconds'),
            'started_qatar': datetime.fromtimestamp(start_epoch, QATAR).isoformat(timespec='seconds')}


def format_elapsed(seconds):
    s = max(0, int(seconds))
    return '%d:%02d:%02d' % (s // 3600, s % 3600 // 60, s % 60) if s >= 3600 else '%02d:%02d' % (s // 60, s % 60)


def banner_text(participant, trial, elapsed_s):
    return '%s · %s · REC %s' % (participant, trial, format_elapsed(elapsed_s))


def describe(folder):
    """One line for stop_side_session.sh: participant/trial from config.json, else from the folder name."""
    try:
        with open(os.path.join(folder, 'config.json')) as f:
            c = json.load(f)
        if c.get('participant') is not None:
            return 'participant %s | trial %s' % (c['participant'], c.get('trial'))
    except (OSError, ValueError):
        pass
    parsed = parse_folder_name(folder)
    if parsed and parsed[2]:
        return 'participant/trial (from folder name, config.json not readable): %s' % parsed[2]
    return 'participant/trial: not recorded (session started before v3.9.0)'


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'sanitize':
        print(sanitize(sys.argv[2], sys.argv[3]))
    elif len(sys.argv) == 3 and sys.argv[1] == 'describe':
        print(describe(sys.argv[2]))
    else:
        sys.exit(__doc__)
