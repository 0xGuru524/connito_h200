#!/usr/bin/env bash
# Connito miner supervisor: training + model_io (checkpoint download / chain commit).
#
# Default YAML for this host (single miner). Edit DEFAULT_MINER_CONFIG or override:
#   MINER_CONFIG=other.yaml ./miner.sh start
#   ./miner.sh start /path/to/other.yaml
#
# Usage:
#   ./miner.sh start [CONFIG.yaml]
#   ./miner.sh stop | restart | status | log | logs
#
# Env:
#   CONNITO_ROOT_PATH      — repo root for checkpoints (miner.sh sets this to this script's directory)
#   MINER_RUNDIR           — state + logs directory (default: <repo>/.miner)
#   CONNITO_PYTHON         — python interpreter (default: .venv/bin/python or python3)
#   MINER_DEBUG=1          — pass --debug to both processes
#   MINER_EXTRA_ARGS       — extra CLI tokens for both (space-separated, quoted carefully)
#   MINER_START_MODEL_IO=0 — start training only (default: start both)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CONNITO_ROOT_PATH="$ROOT"

# --- Single-miner config (path relative to repo root or absolute) ---
DEFAULT_MINER_CONFIG="checkpoints/miner/connito_key/success_hotkey/legend3/config.yaml"

RUNDIR="${MINER_RUNDIR:-$ROOT/.miner}"
declare -a PY_ARGS=( )

TRAIN_PID="$RUNDIR/train.pid"
IO_PID="$RUNDIR/model_io.pid"
TRAIN_LOG="$RUNDIR/train.log"
IO_LOG="$RUNDIR/model_io.log"

mkdir -p "$RUNDIR"

resolve_python() {
	if [[ -n "${CONNITO_PYTHON:-}" ]]; then
		echo "$CONNITO_PYTHON"
	elif [[ -x "$ROOT/.venv/bin/python" ]]; then
		echo "$ROOT/.venv/bin/python"
	elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
		echo "${VIRTUAL_ENV}/bin/python"
	else
		command -v python3
	fi
}

PYTHON="$(resolve_python)"

resolve_config() {
	# Precedence: CLI arg > MINER_CONFIG / CONFIG_PATH > DEFAULT_MINER_CONFIG
	local c="${MINER_CONFIG:-${CONFIG_PATH:-}}"
	if [[ -n "${1:-}" ]]; then
		c="$1"
	fi
	if [[ -z "$c" ]]; then
		c="$DEFAULT_MINER_CONFIG"
	fi
	if [[ "$c" != /* ]]; then
		c="$ROOT/$c"
	fi
	if [[ ! -f "$c" ]]; then
		echo "miner.sh: config file not found: $c" >&2
		exit 1
	fi
	echo "$c"
}

build_py_args_array() {
	local cfg="$1"
	PY_ARGS=( )
	if [[ -n "$cfg" ]]; then
		PY_ARGS+=(--path "$cfg")
	fi
	if [[ "${MINER_DEBUG:-0}" == "1" ]]; then
		PY_ARGS+=(--debug)
	fi
	if [[ -n "${MINER_EXTRA_ARGS:-}" ]]; then
		# shellcheck disable=SC2206
		PY_ARGS+=($MINER_EXTRA_ARGS)
	fi
}

is_running() {
	local pid="$1"
	[[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

read_pid() {
	local f="$1"
	if [[ -f "$f" ]]; then
		tr -d ' \n' <"$f"
	else
		echo ""
	fi
}

stop_one() {
	local name="$1"
	local pidfile="$2"
	local pid
	pid="$(read_pid "$pidfile")"
	if [[ -z "$pid" ]]; then
		echo "miner.sh: no pid file for $name ($pidfile)"
		return 0
	fi
	if ! is_running "$pid"; then
		echo "miner.sh: $name pid $pid not running; removing stale pid file"
		rm -f "$pidfile"
		return 0
	fi
	echo "miner.sh: stopping $name (pid $pid)..."
	kill -TERM "$pid" 2>/dev/null || true
	local i=0
	while is_running "$pid" && [[ $i -lt 60 ]]; do
		sleep 1
		i=$((i + 1))
	done
	if is_running "$pid"; then
		echo "miner.sh: $name did not exit; sending SIGKILL"
		kill -KILL "$pid" 2>/dev/null || true
	fi
	rm -f "$pidfile"
}

cmd_start() {
	local cfg
	cfg="$(resolve_config "${1:-}")"
	build_py_args_array "$cfg"

	export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

	if [[ -f "$TRAIN_PID" ]] && is_running "$(read_pid "$TRAIN_PID")"; then
		echo "miner.sh: train already running (pid $(read_pid "$TRAIN_PID"))" >&2
		exit 1
	fi
	if [[ "${MINER_START_MODEL_IO:-1}" != "0" ]]; then
		if [[ -f "$IO_PID" ]] && is_running "$(read_pid "$IO_PID")"; then
			echo "miner.sh: model_io already running (pid $(read_pid "$IO_PID"))" >&2
			exit 1
		fi
	fi

	echo "miner.sh: starting train → $TRAIN_LOG"
	nohup "$PYTHON" -u "$ROOT/connito/miner/train.py" "${PY_ARGS[@]}" >>"$TRAIN_LOG" 2>&1 &
	echo $! >"$TRAIN_PID"
	echo "miner.sh: train pid $(read_pid "$TRAIN_PID")"

	if [[ "${MINER_START_MODEL_IO:-1}" != "0" ]]; then
		echo "miner.sh: starting model_io → $IO_LOG"
		nohup "$PYTHON" -u "$ROOT/connito/miner/model_io.py" "${PY_ARGS[@]}" >>"$IO_LOG" 2>&1 &
		echo $! >"$IO_PID"
		echo "miner.sh: model_io pid $(read_pid "$IO_PID")"
	fi
}

cmd_stop() {
	stop_one "train" "$TRAIN_PID"
	if [[ "${MINER_START_MODEL_IO:-1}" != "0" ]] || [[ -f "$IO_PID" ]]; then
		stop_one "model_io" "$IO_PID"
	fi
}

cmd_status() {
	local tp ip
	tp="$(read_pid "$TRAIN_PID")"
	ip="$(read_pid "$IO_PID")"
	echo "RUNDIR=$RUNDIR"
	echo "PYTHON=$PYTHON"
	if [[ -n "$tp" ]] && is_running "$tp"; then
		echo "train: running pid=$tp log=$TRAIN_LOG"
		ps -p "$tp" -o pid,cmd= 2>/dev/null || true
	else
		echo "train: stopped"
	fi
	if [[ -n "$ip" ]] && is_running "$ip"; then
		echo "model_io: running pid=$ip log=$IO_LOG"
		ps -p "$ip" -o pid,cmd= 2>/dev/null || true
	else
		echo "model_io: stopped"
	fi
}

cmd_log() {
	local mode="${1:-}"
	if [[ "$mode" == "train" ]]; then
		exec tail -n 200 -f "$TRAIN_LOG"
	elif [[ "$mode" == "io" ]] || [[ "$mode" == "model_io" ]]; then
		exec tail -n 200 -f "$IO_LOG"
	else
		echo "miner.sh: following both logs (Ctrl+C to exit)"
		tail -n 80 "$TRAIN_LOG" "$IO_LOG"
		echo "--- streaming (train | model_io interleaved) ---"
		tail -n 0 -f "$TRAIN_LOG" "$IO_LOG"
	fi
}

usage() {
	cat <<EOF
Connito miner: train.py + model_io.py

  Config: edit DEFAULT_MINER_CONFIG in miner.sh (current: $DEFAULT_MINER_CONFIG)

  ./miner.sh start [CONFIG.yaml]   # optional YAML overrides default
  ./miner.sh stop | restart [CONFIG.yaml] | status
  ./miner.sh log [train|io]        # tail -f (default: both logs)

Env: MINER_CONFIG / CONFIG_PATH (override default), MINER_RUNDIR, CONNITO_PYTHON,
     MINER_DEBUG=1, MINER_EXTRA_ARGS, MINER_START_MODEL_IO=0 (train only)
EOF
}

main() {
	local sub="${1:-}"
	shift || true
	case "$sub" in
	start)
		cmd_start "${1:-}"
		;;
	stop)
		cmd_stop
		;;
	restart)
		cmd_stop
		sleep 2
		cmd_start "${1:-}"
		;;
	status)
		cmd_status
		;;
	log | logs)
		cmd_log "${1:-}"
		;;
	-h | --help | help | "")
		usage
		;;
	*)
		echo "miner.sh: unknown command: $sub" >&2
		usage >&2
		exit 1
		;;
	esac
}

main "$@"
