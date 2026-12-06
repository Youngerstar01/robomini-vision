#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

try:
    from robomini_interfaces.msg import RuneState
except Exception:
    RuneState = None

COLOR_RANGES = {
    "blue": [(95, 110, 110, 112)],
    "red": [(0, 110, 110, 12), (168, 110, 110, 180)],
}

STATE_STYLE = {
    "pending": ((0, 220, 255), "PENDING"),
    "active": ((80, 255, 120), "ACTIVE"),
    "unknown": ((220, 220, 220), "UNKNOWN"),
}

class RuneVision(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("rune_vision")
        self.args = args
        self.bridge = CvBridge()

        if args.color == "blue":
            self.ranges = [(95, 110, 110, 112)]
        else:
            self.ranges = [(0, 110, 110, 12), (168, 110, 110, 180)]
        if args.h_min >= 0 or args.h_max >= 0:
            lo_h = args.h_min if args.h_min >= 0 else self.ranges[0][0]
            hi_h = args.h_max if args.h_max >= 0 else self.ranges[0][3]
            self.ranges = [(lo_h, args.s_min, args.v_min, hi_h)]

        os.makedirs(args.save_dir, exist_ok=True)

        self.sub = self.create_subscription(
            Image, args.topic, self.on_image, qos_profile_sensor_data
        )

        self.truth = None
        self.show_truth = args.debug_truth
        if RuneState is not None:
            self.create_subscription(RuneState, "/rune/state", self.on_state, 10)
        elif args.debug_truth:
            self.get_logger().warn("未找到 robomini_interfaces，真值对照不可用")

        self.frames = 0
        self.fps = 0.0
        self._t_prev = time.time()
        self._last_report = 0.0
        self._last_auto_save = time.time()
        self.get_logger().info(
            f"订阅 {args.topic}，颜色={args.color}，HSV={self.ranges}。"
            "按键 s 保存帧，d 切换真值对照，q 退出。"
        )

    def on_state(self, msg):
        self.truth = list(msg.target_states)

    def on_image(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().error(f"图像转换失败: {exc}")
            return

        vis, mask, dets = self.process(frame)

        self.frames += 1
        now = time.time()
        if now - self._t_prev >= 1.0:
            self.fps = self.frames / (now - self._t_prev)
            self.frames = 0
            self._t_prev = now

        if self.args.show:
            self.draw_hud(vis, dets, mask)
            cv2.imshow("rune_vision", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                raise KeyboardInterrupt
            if key == ord("s"):
                self.save_snapshot(frame, mask, vis)
            if key == ord("d"):
                self.show_truth = not self.show_truth

        if now - self._last_report >= 1.0:
            self._last_report = now
            self.report(dets)

        if self.args.auto_save > 0 and now - self._last_auto_save >= self.args.auto_save:
            self._last_auto_save = now
            self.save_snapshot(frame, mask, vis)

    def process(self, frame: np.ndarray):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = self.build_mask(hsv)
        dets = self.detect(mask)
        vis = frame.copy()
        for d in dets:
            self.draw_target(vis, d)
        return vis, mask, dets

    def build_mask(self, hsv: np.ndarray) -> np.ndarray:
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo_h, s_min, v_min, hi_h in self.ranges:
            lower = np.array([lo_h, s_min, v_min], np.uint8)
            upper = np.array([hi_h, 255, 255], np.uint8)
            mask |= cv2.inRange(hsv, lower, upper)
        if self.args.open_ksize > 0:
            k = np.ones((self.args.open_ksize, self.args.open_ksize), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        return mask

    def detect(self, mask: np.ndarray):
        n, labels, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        bars = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.args.min_bar_area:
                continue
            if max(w, h) < 8:
                continue
            bars.append({
                "center": cent[i],
                "bbox": (int(x), int(y), int(w), int(h)),
                "area": int(area),
            })

        if not bars:
            return []

        pts = np.array([b["center"] for b in bars], dtype=np.float64)
        m = len(bars)
        parent = list(range(m))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(m):
            for j in range(i + 1, m):
                if np.linalg.norm(pts[i] - pts[j]) < self.args.cluster_dist:
                    union(i, j)

        groups = {}
        for i in range(m):
            groups.setdefault(find(i), []).append(i)

        dets = []
        for ids in groups.values():
            nbars = len(ids)
            gpts = pts[ids]
            cx, cy = gpts.mean(axis=0)
            x0 = min(bars[i]["bbox"][0] for i in ids)
            y0 = min(bars[i]["bbox"][1] for i in ids)
            x1 = max(bars[i]["bbox"][0] + bars[i]["bbox"][2] for i in ids)
            y1 = max(bars[i]["bbox"][1] + bars[i]["bbox"][3] for i in ids)
            pad = 6
            bbox = (x0 - pad, y0 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad)
            lit = sum(bars[i]["area"] for i in ids)

            state, conf, note = self.classify(nbars, gpts)
            dets.append({
                "bbox": bbox,
                "center": (float(cx), float(cy)),
                "bars": nbars,
                "lit": lit,
                "fill": 0.0,
                "state": state,
                "conf": conf,
                "note": note,
            })

        dets.sort(key=lambda d: d["lit"], reverse=True)
        return dets[:5]

    @staticmethod
    def classify(nbars: int, pts):
        if nbars >= 3:
            return "pending", 1.0, f"{nbars}条"
        if nbars == 2:
            return "active", 1.0, "2条"
        if nbars == 1:
            return "unknown", 0.3, "仅1条"
        return "unknown", 0.0, "无"

    def draw_target(self, img: np.ndarray, d: dict) -> None:
        color, label = STATE_STYLE[d["state"]]
        x, y, w, h = d["bbox"]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)

        text = f"{label}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x, max(0, y - th - 8)), (x + tw + 8, y), color, -1)
        cv2.putText(img, text, (x + 4, max(th + 2, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)

        if self.args.verbose:
            info = f"bars={d['bars']} conf={d['conf']:.2f} fill={d['fill']}"
            cv2.putText(img, info, (x, y + h + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    def draw_hud(self, img: np.ndarray, dets, mask) -> None:
        n_pending = sum(1 for d in dets if d["state"] == "pending")
        n_active = sum(1 for d in dets if d["state"] == "active")
        n_unknown = sum(1 for d in dets if d["state"] == "unknown")
        lit_ratio = 100.0 * float((mask > 0).mean())

        lines = [
            f"PENDING {n_pending}   ACTIVE {n_active}   UNKNOWN {n_unknown}",
            f"lit pixels {lit_ratio:.2f}%   fps {self.fps:.1f}",
        ]
        if self.show_truth:
            if self.truth is None:
                lines.append("truth: (waiting /rune/state)")
            else:
                names = {0: "off", 1: "PEND", 2: "ACT"}
                lines.append("truth: " + " ".join(names.get(v, "?") for v in self.truth))
                lines.append(f"img:   detected pending={n_pending} active={n_active}")

        y = 22
        for line in lines:
            cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
            y += 24

        if self.args.show_mask:
            small = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
            h, w = small.shape[:2]
            img[img.shape[0] - h:, img.shape[1] - w:] = small

    def report(self, dets) -> None:
        parts = []
        for i, d in enumerate(dets):
            tag = "PEND" if d["state"] == "pending" else ("ACT" if d["state"] == "active" else "???")
            parts.append(f"#{i}:{tag}(bars={d['bars']})")
        truth = ""
        if self.show_truth and self.truth is not None:
            names = {0: "o", 1: "P", 2: "A"}
            truth = "  truth=" + "".join(names.get(v, "?") for v in self.truth)
        self.get_logger().info(f"检出 {len(dets)} 个靶: " + "  ".join(parts) + truth)

    def save_snapshot(self, frame, mask, vis) -> None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(self.args.save_dir, f"rune_{ts}")
        cv2.imwrite(base + "_raw.png", frame)
        cv2.imwrite(base + "_mask.png", mask)
        cv2.imwrite(base + "_annot.png", vis)
        self.get_logger().info(f"已保存: {base}_raw.png / _mask.png / _annot.png")

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="能量机关灯效识别（任务①）")
    p.add_argument("--topic", default="/camera/image_raw")
    p.add_argument("--color", default="blue", choices=["blue", "red"])
    p.add_argument("--h-min", type=int, default=-1)
    p.add_argument("--h-max", type=int, default=-1)
    p.add_argument("--s-min", type=int, default=110)
    p.add_argument("--v-min", type=int, default=110)
    p.add_argument("--min-area", type=int, default=150)
    p.add_argument("--min-lit", type=int, default=30)
    p.add_argument("--min-bar-area", type=int, default=100)
    p.add_argument("--cluster-dist", type=float, default=75)
    p.add_argument("--max-fill", type=float, default=0.55)
    p.add_argument("--cluster-ksize", type=int, default=9)
    p.add_argument("--open-ksize", type=int, default=0)
    p.add_argument("--save-dir", default=os.path.expanduser("~/rune_frames"))
    p.add_argument("--auto-save", type=float, default=0.0)
    p.add_argument("--no-show", dest="show", action="store_false")
    p.add_argument("--show-mask", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--debug-truth", action="store_true")
    p.set_defaults(show=True)
    return p.parse_args()

def main() -> None:
    args = parse_args()
    rclpy.init()
    node = RuneVision(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if args.show:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
