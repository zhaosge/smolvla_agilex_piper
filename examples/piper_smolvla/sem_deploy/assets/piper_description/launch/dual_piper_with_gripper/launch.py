from ament_index_python.packages import get_package_share_path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration

from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    # 包路径
    dual_piper_path = get_package_share_path('piper_description')
    default_model_path = dual_piper_path / 'urdf/dual_piper.urdf'
    default_rviz_config_path = dual_piper_path / 'rviz/dual_piper.rviz'

    # ---- Launch 参数 ----
    gui_arg = DeclareLaunchArgument(
        name='gui',
        default_value='false',  # ✅ 默认关闭 GUI
        choices=['true', 'false'],
        description='Flag to enable joint_state_publisher_gui'
    )

    use_fake_joint_state_arg = DeclareLaunchArgument(
        name='use_fake_joint_state',
        default_value='false',
        choices=['true', 'false'],
        description='Whether to launch joint_state_publisher for fake motion (set false for real robot)'
    )

    model_arg = DeclareLaunchArgument(
        name='model',
        default_value=str(default_model_path),
        description='Absolute path to dual_piper urdf file'
    )

    rviz_arg = DeclareLaunchArgument(
        name='rvizconfig',
        default_value=str(default_rviz_config_path),
        description='Absolute path to rviz config file'
    )

    # ---- Robot description ----
    robot_description = ParameterValue(
        Command(['xacro ', LaunchConfiguration('model')]),
        value_type=str
    )

    # ---- robot_state_publisher ----
    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description}],
        output='screen'
    )

    # ---- joint_state_publisher (仅在 use_fake_joint_state=true 时启用) ----
    joint_state_publisher_node = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        condition=IfCondition(LaunchConfiguration('use_fake_joint_state'))
    )

    joint_state_publisher_gui_node = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        parameters=[{'rate': 50.0}],
        condition=IfCondition(LaunchConfiguration('gui'))
    )

    # ---- RViz2 ----
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', LaunchConfiguration('rvizconfig')],
    )

    return LaunchDescription([
        gui_arg,
        use_fake_joint_state_arg,
        model_arg,
        rviz_arg,
        robot_state_publisher_node,
        joint_state_publisher_node,
        joint_state_publisher_gui_node,
        rviz_node,
    ])

