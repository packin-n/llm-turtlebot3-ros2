#!/usr/bin/env bash
# Simulation only (no Nav2) in the background + a command of your choice here.
# Used for the Task 3/4 evaluations, which teleport the robot:
#   scripts/sim_only.sh python3 eval/capture_scenes.py
#   scripts/sim_only.sh python3 eval/eval_approach.py --grounder qwen_flash
#   scripts/sim_only.sh ros2 run turtlebot3_teleop teleop_keyboard
source "$(dirname "$0")/common.sh"
trap cleanup EXIT
start_bg sim ros2 launch hri_robot five_rooms.launch.py gui:=${GUI:-true}
wait_for_topic /camera/image_raw 180 || exit 1
sleep 3
cd "$PROJECT_DIR"
trap "true" INT
"$@"
