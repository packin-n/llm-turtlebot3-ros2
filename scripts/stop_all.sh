#!/usr/bin/env bash
# Kill leftovers (e.g. after closing a terminal without Ctrl+C).
pkill -f teleop_keyboard; pkill -f dialogue_manager; pkill -f cartographer
pkill -f nav2; pkill -f navigation2; pkill -f rviz2; pkill -f ros_gz_bridge
pkill -f "gz sim"; pkill -f robot_state_publisher; pkill -f ruby
sleep 1; echo "remaining ROS/Gazebo processes:"; pgrep -af "ros|gz" | grep -v pgrep || echo "none"
