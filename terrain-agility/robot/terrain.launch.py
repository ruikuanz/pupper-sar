"""Terrain agility, added to a robot stack that is already running (or being launched).

    ros2 launch robot/terrain.launch.py
    ros2 launch robot/terrain.launch.py config:=/path/to/terrain.yaml

Starts, as a plain Python process (no colcon build needed):
  terrain_node.py        camera -> obstacles -> walk around them

The velocity mux must list /terrain_cmd_vel for the node's steering to reach the legs:
see robot/terrain_mux.yaml and the README ("Wiring into the mux").

To include it from your own launch file (e.g. sar-pupper's sar.launch.py):

    from launch.actions import IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    IncludeLaunchDescription(PythonLaunchDescriptionSource("<repo>/terrain-agility/robot/terrain.launch.py"))
"""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = str(HERE.parent / "config" / "terrain.yaml")


def generate_launch_description():
    config = LaunchConfiguration("config")

    def py(script, *args, **kw):
        return ExecuteProcess(cmd=["python3", "-u", str(HERE / script), *args], output="both", **kw)

    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=DEFAULT_CONFIG, description="terrain.yaml to use"),
        py("terrain_node.py", "--config", config, respawn=True, respawn_delay=3.0),
    ])
