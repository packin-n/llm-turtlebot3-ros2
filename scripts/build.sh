#!/usr/bin/env bash
# Build the hri_robot package (run once, and again after adding new files).
set -e
cd "$(dirname "$0")/../ros2_ws"
source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash
[ -f "$HOME/turtlebot3_ws/install/setup.bash" ] && source "$HOME/turtlebot3_ws/install/setup.bash"
colcon build --symlink-install --packages-select hri_robot
echo
echo "Built. Add this line to ~/.bashrc so every terminal knows the package:"
echo "  source $(pwd)/install/setup.bash"
