"""Nav2 (TurtleBot3 configuration) on the saved five-room map.

Contribution: Chen ZiHan - Task 2.ii.

    ros2 launch hri_robot navigation.launch.py                          # ~/maps/five_rooms.yaml
    ros2 launch hri_robot navigation.launch.py map:=/path/to/map.yaml
    ros2 launch hri_robot navigation.launch.py reference_map:=true      # generated map (before SLAM)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def generate_launch_description():
    pkg = get_package_share_directory('hri_robot')
    nav = get_package_share_directory('turtlebot3_navigation2')
    ref = os.path.join(pkg, 'maps', 'five_rooms_reference.yaml')
    map_path = PythonExpression([
        '"', ref, '" if "', LaunchConfiguration('reference_map'), '" == "true" else "',
        LaunchConfiguration('map'), '"'])
    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=os.path.expanduser('~/maps/five_rooms.yaml')),
        DeclareLaunchArgument('reference_map', default_value='false'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(nav, 'launch', 'navigation2.launch.py')),
            launch_arguments={'use_sim_time': 'True', 'map': map_path}.items()),
    ])
