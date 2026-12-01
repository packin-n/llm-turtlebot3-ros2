"""Configuration loading (rooms.yaml, robot.yaml, models.yaml).

Contribution: Chen ZiHan and Qiu Yuxin (joint).
Search order: --config-dir, $HRI_ROBOT_CONFIG_DIR, the installed package
share directory, then ../config relative to this file (source checkout).
"""
from __future__ import annotations

import os

import yaml


def config_dir(explicit: str | None = None) -> str:
    candidates = [explicit, os.environ.get('HRI_ROBOT_CONFIG_DIR')]
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(os.path.join(get_package_share_directory('hri_robot'), 'config'))
    except Exception:  # noqa: BLE001 - ROS not available (tests, eval on a laptop)
        pass
    candidates.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config'))
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, 'rooms.yaml')):
            return c
    raise FileNotFoundError('could not find the config directory (rooms.yaml); use --config-dir')


def load_yaml(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def load_configs(explicit: str | None = None) -> dict:
    d = config_dir(explicit)
    cfgs = {name: load_yaml(os.path.join(d, f'{name}.yaml')) for name in ('rooms', 'robot', 'models')}
    rooms = cfgs['rooms']['rooms']
    cfgs['rooms']['rooms'] = {int(k): v for k, v in rooms.items()}
    cfgs['dir'] = d
    return cfgs
