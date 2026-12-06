#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from robomini_interfaces.msg import GimbalToVision, VisionToGimbal
from rune_vision import RuneVision

TABLE_Z = 0.31
PITCH_AXIS_Z = 0.185
CAM_LOCAL = (0.0, 0.036, 0.075)
MUZ_LOCAL = (0.0, 0.095, 0.0)
TARGET_AXIS_Z = 0.928
TARGET_R = 0.350

BALL_SPEED = 12.0
GRAVITY = 9.81
YAW_LIMIT = math.radians(90.0)
PITCH_MIN = math.radians(-10.0)
PITCH_MAX = math.radians(45.0)

SITE = {
    "blue": dict(base_yaw=0.0, xy=(0.0, -2.07), plane_y=-0.116),
    "red": dict(base_yaw=math.pi, xy=(0.0, 2.07), plane_y=0.116),
}

CAM_MOUNT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

def yaw_from_delta(dx, dy):
    return math.atan2(-dx, dy)

def solve_ballistic(muzzle, target, speed=BALL_SPEED):
    dx = target[0] - muzzle[0]
    dy = target[1] - muzzle[1]
    dz = target[2] - muzzle[2]
    d = math.hypot(dx, dy)
    yaw = yaw_from_delta(dx, dy)
    if d < 1e-6:
        return yaw, PITCH_MAX if dz > 0 else PITCH_MIN

    def err(theta):
        c = math.cos(theta)
        return d * math.tan(theta) - 0.5 * GRAVITY * d * d / (speed * speed * c * c) - dz

    if err(PITCH_MIN) > 0:
        return yaw, PITCH_MIN
    if err(PITCH_MAX) < 0:
        return yaw, PITCH_MAX
    lo, hi = PITCH_MIN, PITCH_MAX
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if err(mid) < 0:
            lo = mid
        else:
            hi = mid
    return yaw, 0.5 * (lo + hi)

def flight_time(muzzle, target, pitch, speed=BALL_SPEED):
    dx = target[0] - muzzle[0]
    dy = target[1] - muzzle[1]
    return math.hypot(dx, dy) / max(speed * math.cos(pitch), 1e-3)

class AimSolver(Node):
    def __init__(self, args):
        super().__init__("aim_solver")
        self.args = args
        self.site = SITE[args.team]
        self.bridge = CvBridge()

        self.K = None
        self.gimbal = None
        self.speed = BALL_SPEED
        self.t_prev = None
        self.theta_prev = None
        self.omega = 0.0

        det_args = argparse.Namespace(
            color=args.team, h_min=-1, h_max=-1, s_min=110, v_min=110,
            min_bar_area=100, cluster_dist=75, min_area=150, min_lit=30,
            max_fill=0.55, cluster_ksize=9, open_ksize=0, show=False,
            verbose=False, save_dir="/tmp", topic="dummy", debug_truth=False,
            show_mask=False, auto_save=0,
        )
        self.detector = RuneVision(det_args)

        self.create_subscription(Image, "/camera/image_raw", self.on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, 10)
        self.create_subscription(GimbalToVision, "/gimbal_to_vision", self.on_gimbal, 10)
        self.pub = self.create_publisher(VisionToGimbal, "/vision_to_gimbal", 10)
        self.get_logger().info(f"aim_solver 就绪（{args.team} 方），等待图像/内参/云台")

    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.get_logger().info(
                f"内参 fx={self.K[0,0]:.1f} fy={self.K[1,1]:.1f} "
                f"cx={self.K[0,2]:.1f} cy={self.K[1,2]:.1f}")

    def on_gimbal(self, msg):
        self.gimbal = msg
        if msg.bullet_speed > 1.0:
            self.speed = float(msg.bullet_speed)

    def _pitch_axis_world(self):
        return np.array([self.site["xy"][0], self.site["xy"][1], TABLE_Z + PITCH_AXIS_Z])

    def _rot(self, yaw, pitch):
        return rot_z(self.site["base_yaw"] + yaw) @ rot_x(pitch)

    def on_image(self, msg):
        if self.K is None or self.gimbal is None:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        _, _, dets = self.detector.process(frame)

        target = next((d for d in dets if d["state"] == "pending"), None)
        if target is None:
            if self.args.control:
                self.pub.publish(self._hold())
            return

        yaw, pitch, tgt, dst = self.solve(target)
        if yaw is None:
            return

        if self.args.control:
            cmd = VisionToGimbal()
            cmd.mode = 2 if self.args.fire else 1
            cmd.yaw = float(yaw)
            cmd.pitch = float(pitch)
            self.pub.publish(cmd)

        self.get_logger().info(
            f"目标 yaw={math.degrees(yaw):+6.1f}° pitch={math.degrees(pitch):+6.1f}° "
            f"靶心=({tgt[0]:+.3f},{tgt[2]:.3f}) d={dst:.3f}m "
            f"ω={math.degrees(self.omega):+6.1f}°/s 云台 "
            f"y={math.degrees(self.gimbal.yaw):+6.1f}° p={math.degrees(self.gimbal.pitch):+6.1f}°")

    def solve(self, det):
        x, y, w, h = det["bbox"]
        u, v = x + w / 2.0, y + h / 2.0
        ray = np.linalg.inv(self.K) @ np.array([u, v, 1.0])
        ray /= np.linalg.norm(ray)

        axis = self._pitch_axis_world()

        R_meas = self._rot(float(self.gimbal.yaw), float(self.gimbal.pitch))
        p_cam = R_meas @ np.array(CAM_LOCAL) + axis
        d = R_meas @ (CAM_MOUNT @ ray)
        if abs(d[1]) < 1e-6:
            return None, None, np.zeros(3), 0.0
        t = (self.site["plane_y"] - p_cam[1]) / d[1]
        if t <= 0:
            return None, None, np.zeros(3), 0.0
        tgt = p_cam + t * d

        ang = math.atan2(tgt[2] - TARGET_AXIS_Z, tgt[0])
        tgt = np.array([TARGET_R * math.cos(ang), tgt[1],
                        TARGET_AXIS_Z + TARGET_R * math.sin(ang)])

        yaw_cmd = float(self.gimbal.yaw)
        pitch_cmd = float(self.gimbal.pitch)
        t_flight = 0.0
        for _ in range(2):
            R_cmd = self._rot(yaw_cmd, pitch_cmd)
            p_muz = R_cmd @ np.array(MUZ_LOCAL) + axis
            t_flight = flight_time(p_muz, tgt, pitch_cmd, self.speed)
            yaw_cmd, pitch_cmd = solve_ballistic(p_muz, tgt, self.speed)

        dist = float(np.linalg.norm(tgt - axis))
        self._track(ang, t_flight)

        if self.args.lead and abs(self.omega) > 0.05:
            ang2 = ang + self.omega * t_flight
            tgt2 = np.array([TARGET_R * math.cos(ang2), tgt[1],
                             TARGET_AXIS_Z + TARGET_R * math.sin(ang2)])
            for _ in range(2):
                R_cmd = self._rot(yaw_cmd, pitch_cmd)
                p_muz = R_cmd @ np.array(MUZ_LOCAL) + axis
                yaw_cmd, pitch_cmd = solve_ballistic(p_muz, tgt2, self.speed)

        yaw_cmd = max(-YAW_LIMIT, min(YAW_LIMIT, yaw_cmd))
        pitch_cmd = max(PITCH_MIN, min(PITCH_MAX, pitch_cmd))
        return yaw_cmd, pitch_cmd, tgt, dist

    def _track(self, ang, t_flight):
        now = time.time()
        if self.t_prev is not None and self.theta_prev is not None:
            dt = now - self.t_prev
            if 1e-3 < dt < 0.2:
                dth = math.atan2(math.sin(ang - self.theta_prev),
                                 math.cos(ang - self.theta_prev))
                a = 0.35
                self.omega = (1 - a) * self.omega + a * (dth / dt)
        self.t_prev = now
        self.theta_prev = ang

    def _hold(self):
        cmd = VisionToGimbal()
        cmd.mode = 1
        cmd.yaw = float(self.gimbal.yaw)
        cmd.pitch = float(self.gimbal.pitch)
        return cmd

def parse_args():
    p = argparse.ArgumentParser(description="任务③ 位姿解算与转角")
    p.add_argument("--team", default="blue", choices=["blue", "red"])
    p.add_argument("--control", action="store_true",
                   help="发布 /vision_to_gimbal；不加只打印")
    p.add_argument("--fire", action="store_true",
                   help="配合 --control：控制云台并开火（mode=2）；不加只转不开火")
    p.add_argument("--lead", action="store_true",
                   help="按估计角速度做提前量（打转动靶时开）")
    p.add_argument("--no-ballistic", action="store_true",
                   help="关闭重力补偿，仅用于对比实验")
    return p.parse_args()

def main():
    args = parse_args()
    if args.no_ballistic:
        global GRAVITY
        GRAVITY = 0.0
    rclpy.init()
    node = AimSolver(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
