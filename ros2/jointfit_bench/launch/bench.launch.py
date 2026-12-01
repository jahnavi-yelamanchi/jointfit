"""Excitation + logging. fake:=true adds a simulated joint; otherwise point command_topic at your controller."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as C, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    args = dict(fake="true", joint="knee", mode="position", amplitude="0.5", duration="12.0",
                output="jointfit_train.csv", command_topic="/forward_position_controller/commands")
    return LaunchDescription([
        *[DeclareLaunchArgument(k, default_value=v) for k, v in args.items()],
        Node(package="jointfit_bench", executable="fake_joint_node", condition=IfCondition(C("fake")),
             parameters=[PathJoinSubstitution([FindPackageShare("jointfit_bench"), "config", "fake_joint.yaml"]),
                         {"command_topic": C("command_topic")}]),
        Node(package="jointfit_bench", executable="excitation_node", output="screen", on_exit=Shutdown(),
             parameters=[{k: C(k) for k in ("joint", "mode", "output", "command_topic")} |
                         {"amplitude": C("amplitude"), "duration": C("duration")}]),
    ])
