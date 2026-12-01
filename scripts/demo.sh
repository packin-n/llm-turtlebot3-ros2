#!/usr/bin/env bash
# Task 5 - the whole system in ONE terminal:
#   Gazebo + Nav2 (+RViz) in the background, the chat robot in this terminal.
#   Extra arguments are passed to the dialogue manager, e.g.
#     scripts/demo.sh --parser qwen_flash --vlm gemma4 --grounder qwen_flash
#   Environment: GUI=false (no Gazebo window), MAP=/path/map.yaml, REF_MAP=true
source "$(dirname "$0")/common.sh"
trap cleanup EXIT
GUI=${GUI:-true}
MAP=${MAP:-$HOME/maps/five_rooms.yaml}
NAV_ARGS="map:=$MAP"
if [ "${REF_MAP:-false}" = true ] || [ ! -f "$MAP" ]; then
  echo "[info] using the generated reference map (no SLAM map at $MAP)"
  NAV_ARGS="reference_map:=true"
fi
start_bg sim ros2 launch hri_robot five_rooms.launch.py gui:=$GUI
wait_for_topic /camera/image_raw 180 || exit 1
start_bg nav2 ros2 launch hri_robot navigation.launch.py $NAV_ARGS
wait_for_node bt_navigator 90
cd "$PROJECT_DIR"
trap "true" INT          # Ctrl+C is handled by the chat (cancel action / quit)
python3 -m hri_robot.dialogue_manager --log-dir "$PROJECT_DIR/logs" "$@"
