"""Five-room house world + TurtleBot3 waffle_pi (ROS 2 Jazzy, Gazebo Harmonic).

Contribution: Chen ZiHan and Qiu Yuxin (joint) - Task 1.  Adapted from turtlebot3_gazebo/turtlebot3_house.launch.py.

    ros2 launch hri_robot five_rooms.launch.py                   # with GUI
    ros2 launch hri_robot five_rooms.launch.py gui:=false        # headless (faster)
    ros2 launch hri_robot five_rooms.launch.py primitives:=true  # simple shapes only (very slow PCs)
    ros2 launch hri_robot five_rooms.launch.py gui_gpu:=true     # draw the window on the GPU (not on WSL)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, GroupAction,
                            IncludeLaunchDescription, SetEnvironmentVariable)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def generate_launch_description():
    pkg = get_package_share_directory('hri_robot')
    tb3 = get_package_share_directory('turtlebot3_gazebo')
    ros_gz_sim = get_package_share_directory('ros_gz_sim')
    tb3_launch = os.path.join(tb3, 'launch')

    use_sim_time = LaunchConfiguration('use_sim_time')
    gui = LaunchConfiguration('gui')
    gui_gpu = LaunchConfiguration('gui_gpu')
    fuel_world = os.path.join(pkg, 'worlds', 'five_rooms.world')
    prim_world = os.path.join(pkg, 'worlds', 'five_rooms_primitives.world')
    world = PythonExpression([
        '"', prim_world, '" if "', LaunchConfiguration('primitives'), '" == "true" else "', fuel_world, '"'])

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('x_pose', default_value='-2.0'),
        DeclareLaunchArgument('y_pose', default_value='-2.0'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('gui_gpu', default_value='false'),
        DeclareLaunchArgument('primitives', default_value='false'),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(tb3, 'models')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(pkg, 'models')),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(ros_gz_sim, 'launch', 'gz_sim.launch.py')),
            launch_arguments={'gz_args': ['-r -s -v2 ', world], 'on_exit_shutdown': 'true'}.items()),
        # GUI window. On WSL the ogre2 window hangs or triggers GPU driver resets through
        # Mesa D3D12, so by default it renders in software (llvmpipe); the server and the
        # robot camera still use the GPU. gui_gpu:=true renders the window on the GPU.
        GroupAction(scoped=True, condition=IfCondition(gui), actions=[
            SetEnvironmentVariable('GALLIUM_DRIVER', 'llvmpipe', condition=UnlessCondition(gui_gpu)),
            SetEnvironmentVariable('LIBGL_ALWAYS_SOFTWARE', '1', condition=UnlessCondition(gui_gpu)),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(ros_gz_sim, 'launch', 'gz_sim.launch.py')),
                launch_arguments={'gz_args': '-g -v2 ', 'on_exit_shutdown': 'true'}.items()),
        ]),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(tb3_launch, 'robot_state_publisher.launch.py')),
            launch_arguments={'use_sim_time': use_sim_time}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(tb3_launch, 'spawn_turtlebot3.launch.py')),
            launch_arguments={'x_pose': LaunchConfiguration('x_pose'),
                              'y_pose': LaunchConfiguration('y_pose')}.items()),
    ])
