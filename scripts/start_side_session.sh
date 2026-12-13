#!/bin/bash
# v3.0 side-camera session: Pi screen + web dashboard + recording.  Settings: config/side.env
# v3.9.0: scripts/start_side_session.sh [PARTICIPANT] [TRIAL]   (or env PARTICIPANT= TRIAL=)
#   neither given + display + zenity -> one dialog; otherwise participant "unknown", trial "trial" (with a printed note).
cd "$(dirname "$0")/.." || exit 1
P_IN="${1:-${PARTICIPANT:-}}"; T_IN="${2:-${TRIAL:-}}"
[ -f config/side.env ] && { set -a; source config/side.env; set +a; }
pkill -f side_view.py 2>/dev/null
for _ in $(seq 1 20); do pgrep -f "04_run_tracker.py|07_side_session.py" >/dev/null || break; sleep 0.5; done
if pgrep -f "04_run_tracker.py|07_side_session.py" >/dev/null; then echo "already running - scripts/stop_side_session.sh first"; exit 0; fi
san() { python3 -m gait3d.session_id sanitize "$1" "$2"; }      # [A-Za-z0-9_-], max 24 chars, else fallback
LAST_P=$(head -n1 runs/LAST_PARTICIPANT 2>/dev/null); [ -n "$LAST_P" ] && LAST_P=$(san "$LAST_P" "")
if [ -z "$P_IN" ] && [ -z "$T_IN" ]; then
  if { [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; } && command -v zenity >/dev/null 2>&1; then
    HINT="Participant ID (a code such as P01, not a name)"
    TXT="Enter a code, never a name."
    [ -n "$LAST_P" ] && TXT="$TXT  Last participant: $LAST_P  (leave the first field empty to use $LAST_P again)."
    ANS=$(zenity --forms --title="Gait recording" --text="$TXT" --separator='|' \
          --add-entry="$HINT" --add-entry="Trial name (e.g. normal_walk)") || {
      echo "cancelled in the dialog - nothing was started"; exit 1; }
    P_IN="${ANS%%|*}"; T_IN="${ANS#*|}"
    [ -z "$P_IN" ] && P_IN="$LAST_P"
  else
    echo "NOTE: no participant/trial given and no dialog possible ($(command -v zenity >/dev/null 2>&1 || echo 'zenity is not installed')$( [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] || echo '; no display'))."
    echo "NOTE: recording as participant 'unknown', trial 'trial'.  Use: scripts/start_side_session.sh P01 normal_walk"
  fi
fi
PART=$(san "$P_IN" unknown); TRIAL_N=$(san "$T_IN" trial)
D=runs/side_session_$(date +%Y%m%d_%H%M%S)_${PART}_${TRIAL_N}; mkdir -p "$D"
[ "$PART" != "unknown" ] && echo "$PART" > runs/LAST_PARTICIPANT
export DISPLAY=${DISPLAY:-:0}
ARGS=(--out "$D" --participant "$PART" --trial "$TRIAL_N" --source "${SOURCE:-L=cam0,R=cam1}" --seconds "${MAX_SECONDS:-3600}" --web-port "${WEB_PORT:-8080}")
[ "${SAVE_VIDEO:-1}" = "0" ] && ARGS+=(--no-video)
[ "${MARKERS:-0}" = "1" ] && ARGS+=(--markers)
[ -n "${SHANK_SEED:-}" ] && ARGS+=(--shank-seed "$SHANK_SEED")
[ -n "${MARKER_RADIUS:-}" ] && ARGS+=(--marker-radius "$MARKER_RADIUS")
[ -n "${MARKER_VMIN:-}" ] && ARGS+=(--marker-vmin "$MARKER_VMIN")
[ -n "${MARKER_COLOR:-}" ] && ARGS+=(--marker-color "$MARKER_COLOR")
nohup python3 -u scripts/07_side_session.py "${ARGS[@]}" > "$D/run.log" 2>&1 &
echo "$D" > runs/LAST_SESSION
echo "started: $D  participant $PART | trial $TRIAL_N  (web: http://$(hostname -I | awk '{print $1}'):${WEB_PORT:-8080})"
