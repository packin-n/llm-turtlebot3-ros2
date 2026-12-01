#!/usr/bin/env bash
# Task 2.ii - build the SLAM map in ONE terminal.
#   Gazebo + Cartographer (+RViz) run in the background, teleop runs here.
#   Drive through all five rooms, then press Ctrl+C in teleop: the map is saved
#   to ~/maps/five_rooms.{pgm,yaml} and everything is shut down.
source "$(dirname "$0")/common.sh"
trap cleanup EXIT
GUI=${GUI:-true}
start_bg sim ros2 launch hri_robot five_rooms.launch.py gui:=$GUI
wait_for_topic /scan 180 || exit 1
start_bg cartographer ros2 launch turtlebot3_cartographer cartographer.launch.py use_sim_time:=True
wait_for_topic /map 60
echo
echo "=== Drive with W/A/S/D/X (press W several times to speed up), S = stop."
echo "=== Visit all five rooms slowly, then press Ctrl+C here to save the map."
trap "true" INT          # Ctrl+C ends teleop but not this script
ros2 run turtlebot3_teleop teleop_keyboard || true
mkdir -p "$HOME/maps"
echo "[save] writing ~/maps/five_rooms ..."
ros2 run nav2_map_server map_saver_cli -f "$HOME/maps/five_rooms" --ros-args \
  -p use_sim_time:=true -p map_subscribe_transient_local:=false -p save_map_timeout:=10.0
ls -l "$HOME"/maps/five_rooms.*
