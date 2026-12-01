import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'hri_robot'


def files(pattern):
    return [f for f in glob(pattern) if os.path.isfile(f)]


def tree(root):
    """data_files entries for a whole directory tree (the Gazebo models)."""
    out = []
    for d, _, fs in os.walk(root):
        if fs:
            out.append((os.path.join('share', package_name, d), [os.path.join(d, f) for f in fs]))
    return out


setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', files('launch/*.py')),
        ('share/' + package_name + '/config', files('config/*.yaml')),
        ('share/' + package_name + '/worlds', files('worlds/*.world')),
        ('share/' + package_name + '/maps', files('maps/*')),
        *tree('models'),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='EE5112 Group',
    maintainer_email='student@u.nus.edu',
    description='EE5112 Project 2: VLM-powered interactive assistant robot',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'dialogue_manager = hri_robot.dialogue_manager:main',
            'record_pose = hri_robot.tools_ros:record_pose_main',
            'capture_frame = hri_robot.tools_ros:capture_frame_main',
            'check_models = hri_robot.tools_ros:check_models_main',
        ],
    },
)
