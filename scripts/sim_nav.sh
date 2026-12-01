#!/usr/bin/env bash
# Simulation + Nav2 in the background + a command of your choice here, e.g.
#   scripts/sim_nav.sh python3 eval/eval_e2e.py --trials 20 \
#       --parser deepseek_flash --vlm qwen_flash --grounder qwen_flash
#   scripts/sim_nav.sh ros2 run hri_robot record_pose
source "$(dirname "$0")/common.sh"
trap cleanup EXIT
MAP=${MAP:-$HOME/maps/five_rooms.yaml}
NAV_ARGS="map:=$MAP"
[ -f "$MAP" ] || NAV_ARGS="reference_map:=true"
start_bg sim ros2 launch hri_robot five_rooms.launch.py gui:=${GUI:-true}
wait_for_topic /camera/image_raw 180 || exit 1
start_bg nav2 ros2 launch hri_robot navigation.launch.py $NAV_ARGS
wait_for_node bt_navigator 90
sleep 5
cd "$PROJECT_DIR"
trap "true" INT
"$@"
