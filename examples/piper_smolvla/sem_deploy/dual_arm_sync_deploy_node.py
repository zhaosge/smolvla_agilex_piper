# Project RoboOrchard
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

import json
import os
import sys
import time
from io import BytesIO

import cv_bridge
import numpy as np
import rclpy
import requests
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node, ParameterDescriptor
from sensor_msgs.msg import CameraInfo, Image, JointState
from geometry_msgs.msg import PoseStamped

from deploy_config import DeployConfig

from scipy.spatial.transform import Rotation as R

PACKAGE_DIR = os.path.dirname(__file__)
DEFAULT_CONFIG_PATH = os.environ.get(
    "SMOL_DEPLOY_CONFIG",
    os.path.join(PACKAGE_DIR, "deploy_example.json"),
)

def pose_to_homogeneous(pose_msg):
    # 如果是 PoseStamped，则取其中的 pose
    if hasattr(pose_msg, "pose"):
        pose_msg = pose_msg.pose

    t = np.array([pose_msg.position.x,
                  pose_msg.position.y,
                  pose_msg.position.z])

    quat = [pose_msg.orientation.x,
            pose_msg.orientation.y,
            pose_msg.orientation.z,
            pose_msg.orientation.w]

    R_mat = R.from_quat(quat).as_matrix()

    T = np.eye(4)
    T[:3, :3] = R_mat
    T[:3, 3] = t
    return T



def pose_dict_to_mat(pose_dict):
    """
    支持两种输入：
    - Pydantic 的 PoseConfig（含 .position/.orientation）
    - 原始 dict：{"position":[x,y,z], "orientation":[qx,qy,qz,qw]}
    """
    if pose_dict is None:
        raise ValueError("pose_dict is None —— 配置缺少该字段或未被解析。")

    if hasattr(pose_dict, "position") and hasattr(pose_dict, "orientation"):
        pos = pose_dict.position
        ori = pose_dict.orientation
    elif isinstance(pose_dict, dict):
        pos = pose_dict["position"]
        ori = pose_dict["orientation"]
    else:
        raise TypeError(f"不支持的 pose_dict 类型: {type(pose_dict)}")

    if not (len(pos) == 3 and len(ori) == 4):
        raise ValueError(f"pose 维度错误: position({len(pos)}), orientation({len(ori)})")

    # 复用上面的转换逻辑
    class _Dummy:
        pass
    dummy_pose = _Dummy()
    dummy_pose.position = _Dummy()
    dummy_pose.position.x, dummy_pose.position.y, dummy_pose.position.z = pos
    dummy_pose.orientation = _Dummy()
    dummy_pose.orientation.x, dummy_pose.orientation.y, dummy_pose.orientation.z, dummy_pose.orientation.w = ori
    return pose_to_homogeneous(dummy_pose)

class DeployNode(Node):
    def __init__(self):
        super().__init__("dual_arm_sync_deploy_node")
        self._initialize()

        # action publisher
        self.left_arm_publisher = self.create_publisher(
            JointState, self.config.left_arm_control_topic, 1
        )
        self.right_arm_publisher = self.create_publisher(
            JointState, self.config.right_arm_control_topic, 1
        )

        # subscribers
        self.observation_subs = []
        for obs in self.config.observation:
            if obs == "left_arm":
                self.left_arm_state_sub = Subscriber(
                    self, JointState, self.config.left_arm_state_topic
                )
                self.observation_subs.append(self.left_arm_state_sub)
            elif obs == "right_arm":
                self.right_arm_state_sub = Subscriber(
                    self, JointState, self.config.right_arm_state_topic
                )
                self.observation_subs.append(self.right_arm_state_sub)
            elif obs == "left_rgb":
                self.left_rgb_sub = Subscriber(
                    self, Image, self.config.left_rgb_topic
                )
                self.observation_subs.append(self.left_rgb_sub)
            elif obs == "left_depth":
                self.left_depth_sub = Subscriber(
                    self, Image, self.config.left_depth_topic
                )
                self.observation_subs.append(self.left_depth_sub)
            elif obs == "middle_rgb":
                self.middle_rgb_sub = Subscriber(
                    self, Image, self.config.middle_rgb_topic
                )
                self.observation_subs.append(self.middle_rgb_sub)
            elif obs == "middle_depth":
                self.middle_depth_sub = Subscriber(
                    self, Image, self.config.middle_depth_topic
                )
                self.observation_subs.append(self.middle_depth_sub)
            elif obs == "right_rgb":
                self.right_rgb_sub = Subscriber(
                    self, Image, self.config.right_rgb_topic
                )
                self.observation_subs.append(self.right_rgb_sub)
            elif obs == "right_depth":
                self.right_depth_sub = Subscriber(
                    self, Image, self.config.right_depth_topic
                )
                self.observation_subs.append(self.right_depth_sub)
            elif obs == "left_camera_intrinsic":
                self.left_camera_intrinsic_sub = Subscriber(
                    self, CameraInfo, self.config.left_camera_intrinsic_topic
                )
                self.observation_subs.append(self.left_camera_intrinsic_sub)
            elif obs == "middle_camera_intrinsic":
                self.middle_camera_intrinsic_sub = Subscriber(
                    self, CameraInfo, self.config.middle_camera_intrinsic_topic
                )
                self.observation_subs.append(self.middle_camera_intrinsic_sub)
            elif obs == "right_camera_intrinsic":
                self.right_camera_intrinsic_sub = Subscriber(
                    self, CameraInfo, self.config.right_camera_intrinsic_topic
                )
                self.observation_subs.append(self.right_camera_intrinsic_sub)
            # TODO:confirm msg type
            elif obs == "left_ee_pose":
                self.left_ee_pose_sub = Subscriber(
                    self, PoseStamped, self.config.left_end_pose_topic
                )
                self.observation_subs.append(self.left_ee_pose_sub)
            elif obs == "right_ee_pose":
                self.right_ee_pose_sub = Subscriber(
                    self, PoseStamped, self.config.right_end_pose_topic
                )
                self.observation_subs.append(self.right_ee_pose_sub)
            else:
                raise ValueError(f"Unknown observation type: {obs}")
        self.sync = ApproximateTimeSynchronizer(
            self.observation_subs, queue_size=1, slop=0.05
        )
        self.sync.registerCallback(self._observe_callback)

        self.cv_bridge = cv_bridge.CvBridge()
        self.get_logger().info(
            f"Initialized DeployNode with model server "
            f"{self.config.server_url}"
        )

    def _initialize(self):
        self.declare_parameter(
            "config_file",
            "",
            descriptor=ParameterDescriptor(description="Config path"),
        )
        config_file: str = (
            self.get_parameter("config_file")
            .get_parameter_value()
            .string_value
        )
        if not config_file:
            config_file = DEFAULT_CONFIG_PATH

        if not os.path.exists(config_file):
            raise FileNotFoundError(f"config file {config_file} does not exist!")

        with open(config_file, "r") as f:
            raw_text = f.read()
        try:
            from pydantic import BaseModel
            # v2:
            self.config: DeployConfig = DeployConfig.model_validate_json(raw_text)
        except AttributeError:
            # v1 兼容
            self.config: DeployConfig = DeployConfig.parse_raw(raw_text)

        try:
            mdump = self.config.model_dump()  # pydantic v2
        except Exception:
            mdump = self.config.dict()        # pydantic v1

        self.get_logger().info(f"[DEBUG] parsed keys = {list(mdump.keys())}")
        self.get_logger().info(f"[DEBUG] type(left_cam2ee) = {type(getattr(self.config, 'left_cam2ee', None))}")
        self.get_logger().info(f"[DEBUG] left_cam2ee = {getattr(self.config, 'left_cam2ee', None)}")
        self.get_logger().info(f"[DEBUG] right_cam2ee = {getattr(self.config, 'right_cam2ee', None)}")
        self.get_logger().info(f"[DEBUG] middle_cam2world = {getattr(self.config, 'middle_cam2world', None)}")

        # 转矩阵（严格：失败就抛错）
        self.left_T_cam2ee = pose_dict_to_mat(self.config.left_cam2ee)
        self.right_T_cam2ee = pose_dict_to_mat(self.config.right_cam2ee)
        self.middle_T_cam2world = pose_dict_to_mat(self.config.middle_cam2world)

        self.get_logger().info(f"[DEBUG] left_T_cam2ee[0] = {self.left_T_cam2ee[0]}")
        self.get_logger().info(f"[DEBUG] right_T_cam2ee[0] = {self.right_T_cam2ee[0]}")
        self.get_logger().info(f"[DEBUG] middle_T_cam2world[0] = {self.middle_T_cam2world[0]}")

    def _encode_np_array(self, data) -> BytesIO:
        """Encode numpy array into a binary stream for transmission.

        Args:
            data (np.ndarray): The numpy array to encode.

        Returns:
            BytesIO: A binary stream containing the encoded data.
        """
        buff = BytesIO()
        np.save(buff, data)
        buff.seek(0)
        return buff

    def _request_model_inference(self, request_files):
        """Send a request to the model infer server.

        Args:
            None
        Returns:
            model restult
        """
        response = requests.post(
            self.config.server_url, files=request_files, timeout=5
        )
        if response.status_code != requests.codes.ok:
            self.get_logger().error(
                f"Get an error when request {self.config.server_url}: "
                f"{response.content}"
            )
        # predict_actions = json.loads(response.content)
        predict_actions = response.json()
        return predict_actions

    def _observe_callback(self, *args):
        self.get_logger().info("Executing new inference and sending actions")
        request_files = {}

        # self.get_logger().info("收到同步回调！顺序验证：")
        # for i, (obs, msg) in enumerate(zip(self.config.observation, args)):
        #     # 兼容没有 header 的消息（例如 JointState）
        #     stamp = getattr(getattr(msg, "header", None), "stamp", None)
        #     stamp_str = f"{stamp.sec}.{stamp.nanosec}" if stamp else "N/A"
        #     self.get_logger().info(
        #         f"[{i}] {obs:25s} | type={type(msg).__name__:15s} | stamp={stamp_str}"
        #     )

        left_T_cam2ee = self.left_T_cam2ee
        right_T_cam2ee = self.right_T_cam2ee
        middle_T_world2cam = np.linalg.inv(self.middle_T_cam2world)

        T_rightbase2leftbase = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, -0.6],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        for obs, msg in zip(self.config.observation, args, strict=False):
            if obs in ["left_rgb", "middle_rgb", "right_rgb"]:
                brg_img = self.cv_bridge.imgmsg_to_cv2(
                    msg, desired_encoding="bgr8"
                )
                # rgb_img = cv2.cvtColor(brg_img, cv2.COLOR_BGR2RGB)
                request_files[obs] = (
                    f"{obs}.png",
                    self._encode_np_array(brg_img),
                    "image/png",
                )
            elif obs in ["left_depth", "middle_depth", "right_depth"]:
                depth_img = self.cv_bridge.imgmsg_to_cv2(
                    msg, desired_encoding="passthrough"
                )
                request_files[obs] = (
                    f"{obs}.png",
                    self._encode_np_array(depth_img),
                    "image/png",
                )
            elif obs in [
                "left_camera_intrinsic",
                "middle_camera_intrinsic",
                "right_camera_intrinsic",
            ]:
                request_files[obs] = (
                    f"{obs}.bin",
                    self._encode_np_array(np.array(msg.p).reshape(3, 4)),
                    "application/octet-stream",
                )
            elif obs == "left_arm":
                left_arm_state_msg = msg
                left_joint_state = np.array(left_arm_state_msg.position)
            elif obs == "right_arm":
                right_arm_state_msg = msg
                right_joint_state = np.array(right_arm_state_msg.position)
            # TODO: transfrom to matrix
            elif obs == "left_ee_pose":
                left_ee_pose_msg = msg
                left_T_ee2leftbase = pose_to_homogeneous(left_ee_pose_msg)
            elif obs == "right_ee_pose":
                right_ee_pose_msg = msg
                right_T_ee2rightbase = pose_to_homogeneous(right_ee_pose_msg)
            else:
                raise ValueError(f"Unknown observation type: {obs}")
        joint_state = np.concatenate(
            (left_joint_state, right_joint_state), axis=0
        )
        joint_state = joint_state[None, :]   # shape (1, 14)
        request_files["joint_states"] = (
            "joint_state.bin",
            self._encode_np_array(joint_state),
            "application/octet-stream",
        )
        left_T_world2cam = np.eye(4)  # TODO: get from FK or topic
        right_T_world2cam = np.eye(4)

        # ==== 计算 world2cam ====
        left_T_world2cam = np.linalg.inv(left_T_cam2ee @ left_T_ee2leftbase)
        right_T_world2cam = np.linalg.inv(right_T_cam2ee @ right_T_ee2rightbase @ T_rightbase2leftbase)
        
        request_files["left_T_world2cam"] = (
            "left_T_world2cam.bin",
            self._encode_np_array(left_T_world2cam),
            "application/octet-stream",
        )

        request_files["middle_T_world2cam"] = (
            "middle_T_world2cam.bin",
            self._encode_np_array(middle_T_world2cam),
            "application/octet-stream",
        )

        request_files["right_T_world2cam"] = (
            "right_T_world2cam.bin",
            self._encode_np_array(right_T_world2cam),
            "application/octet-stream",
        )

        request_files["instruction"] = (
            "stack the three bowls on top each other",
            # "Stack three blokcs on the table.",
            # "Pick the blue cup on the mat.",
            BytesIO(self.config.instruction.encode("utf-8")),
            "text/plain",
        )
        predict_actions = self._request_model_inference(request_files)

        if len(predict_actions) == 0:
            self.get_logger().error("No actions received from server.")
            return
        for idx, action in enumerate(predict_actions):
            left_arm_target = action[0:7]
            self.get_logger().info(f"left_arm_target: {left_arm_target}")
            right_arm_target = action[7:14]
            self.get_logger().info(f"right_arm_target: {right_arm_target}")
            self._send_action(left_arm_target, right_arm_target)
            time.sleep(1 / self.config.control_frequency)
            self.get_logger().info(f"Action {idx} sent.")

    def _send_left_arm_action(self, joint_position):
        goal_msg = JointState()
        goal_msg.name = [
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "joint7",
        ]
        goal_msg.position = [float(x) for x in joint_position]   # 转换成 float 列表
        # goal_msg.velocity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0]
        goal_msg.velocity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0]

        # goal_msg.velocity = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0]
        goal_msg.effort = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2]
        self.left_arm_publisher.publish(goal_msg)

    def _send_right_arm_action(self, joint_position):
        goal_msg = JointState()
        goal_msg.name = [
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "joint7",
        ]
        goal_msg.position = [float(x) for x in joint_position]   # 转换成 float 列表
        # goal_msg.velocity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 80.0]
        goal_msg.velocity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0]

        # goal_msg.velocity = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0]
        goal_msg.effort = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2]
        self.right_arm_publisher.publish(goal_msg)

    def _send_action(self, left_arm_target, right_arm_target):
        self._send_left_arm_action(left_arm_target)
        self._send_right_arm_action(right_arm_target)


def main(args=None):
    rclpy.init(args=args)
    excutor = rclpy.executors.MultiThreadedExecutor()
    excutor.add_node(DeployNode())

    try:
        excutor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        excutor.shutdown()


if __name__ == "__main__":
    main(args=sys.argv)
