#!/usr/bin/env bash
# Shared helpers for the one-terminal scripts (source, do not run).
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-$HOME/.hri_logs}"
mkdir -p "$LOG_DIR"
source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash
[ -f "$HOME/turtlebot3_ws/install/setup.bash" ] && source "$HOME/turtlebot3_ws/install/setup.bash"
if [ -f "$PROJECT_DIR/ros2_ws/install/setup.bash" ]; then
  source "$PROJECT_DIR/ros2_ws/install/setup.bash"
else
  echo "Workspace not built yet - run scripts/build.sh first"; exit 1
fi
export TURTLEBOT3_MODEL=waffle_pi
# WSL: render on the GPU (Mesa D3D12) instead of the slow software renderer llvmpipe
export GALLIUM_DRIVER=${GALLIUM_DRIVER:-d3d12}
export MESA_D3D12_DEFAULT_ADAPTER_NAME=${MESA_D3D12_DEFAULT_ADAPTER_NAME:-NVIDIA}
PIDS=()

start_bg() {   # start_bg <name> <command...>   -> runs in background, output to $LOG_DIR/<name>.log
  local name=$1; shift
  echo "[start] $name  (log: $LOG_DIR/$name.log)"
  setsid "$@" > "$LOG_DIR/$name.log" 2>&1 &
  PIDS+=($!)
}

cleanup() {
  echo; echo "[stop] shutting everything down ..."
  for p in "${PIDS[@]}"; do kill -INT -- -"$p" 2>/dev/null; done
  sleep 3
  for p in "${PIDS[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done
  pkill -f "gz sim" 2>/dev/null
  echo "[stop] done"
}

wait_for_topic() {   # wait_for_topic <topic> <timeout_s>
  local t=0
  until ros2 topic list 2>/dev/null | grep -qx "$1"; do
    sleep 2; t=$((t + 2))
    if [ $t -ge "$2" ]; then echo "[warn] $1 not seen after $2 s (see logs in $LOG_DIR)"; return 1; fi
  done
  echo "[ok] $1 is up"
}

wait_for_node() {    # wait_for_node <node> <timeout_s>
  local t=0
  until ros2 node list 2>/dev/null | grep -q "$1"; do
    sleep 2; t=$((t + 2))
    if [ $t -ge "$2" ]; then echo "[warn] node $1 not seen after $2 s"; return 1; fi
  done
  echo "[ok] $1 is up"
}
