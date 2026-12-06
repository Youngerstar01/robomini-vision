#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import math
import time

import rclpy
import numpy as np
from robomini_interfaces.msg import VisionToGimbal

try:
    from robomini_interfaces.msg import RuneState
except Exception:
    RuneState = None

from aim_solver import (AimSolver, solve_ballistic, flight_time,
                        TARGET_R, TARGET_AXIS_Z, MUZ_LOCAL,
                        YAW_LIMIT, PITCH_MIN, PITCH_MAX)

MODE_ORDER = ("fixed", "random_fixed", "small", "big")
STAGE_MODE = {0: "fixed", 1: "random_fixed", 2: "small", 3: "big"}

def angdiff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))

class AnglePredictor:

    def __init__(self, window=0.50, min_samples=6, max_samples=60,
                 jump_tol=math.radians(30.0),
                 target_spacing=math.radians(72.0),
                 rigid_tol=math.radians(12.0),
                 max_omega=math.radians(300.0)):
        self.window = window
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.jump_tol = jump_tol
        self.target_spacing = target_spacing
        self.rigid_tol = rigid_tol
        self.max_omega = max_omega
        self.switch_count = 0
        self.reset()

    def reset(self):
        self.tau = []
        self.ang = []
        self.last_ang = None
        self.omega = 0.0
        self.theta_last = None
        self.t_last = 0.0
        self.ready = False
        self.res_std = 0.0
        self.t_last_obs = 0.0

    @property
    def span(self) -> float:
        return -self.tau[0] if self.tau else 0.0

    def push(self, t, ang):
        if self.last_ang is None:
            self.last_ang = ang
            self.t_last_obs = t
            self.tau = [0.0]
            self.ang = [ang]
            self.theta_last = ang
            self.t_last = t
            return "ok"

        dt = t - self.t_last_obs
        if dt <= 1e-4:
            return "ok"

        d = angdiff(ang, self.last_ang)
        status = "ok"

        if abs(d) > self.jump_tol:
            k = int(round(d / self.target_spacing))
            near_lattice = abs(d - k * self.target_spacing) < self.rigid_tol
            if dt < 0.20 and 0 < abs(k) <= 4 and near_lattice:
                self.ang = [a + d for a in self.ang]
                self.last_ang = ang
                d = 0.0
                status = "switch"
                self.switch_count += 1
            else:
                self.reset()
                self.last_ang = ang
                self.t_last_obs = t
                self.tau = [0.0]
                self.ang = [ang]
                self.theta_last = ang
                self.t_last = t
                return "reset"

        self.tau = [x - dt for x in self.tau]
        self.tau.append(0.0)
        self.ang.append(self.ang[-1] + d)
        self.last_ang = ang
        self.t_last_obs = t
        self.theta_last = ang
        self.t_last = t

        while len(self.tau) > 2 and (
                -self.tau[0] > self.window or len(self.tau) > self.max_samples):
            self.tau.pop(0)
            self.ang.pop(0)
        self._fit()
        return status

    def _fit(self):
        n = len(self.tau)
        if n < self.min_samples:
            self.ready = False
            self.res_std = 0.0
            return
        tau = np.asarray(self.tau, dtype=float)
        th = np.asarray(self.ang, dtype=float)
        w = np.exp(tau / max(self.window / 3.0, 1e-3))

        c = np.polyfit(tau, th, 1, w=w)
        if n >= 8:
            res = th - np.polyval(c, tau)
            s = float(np.std(res))
            if s > 0:
                keep = np.abs(res) < 2.0 * s
                if int(keep.sum()) >= self.min_samples:
                    c = np.polyfit(tau[keep], th[keep], 1, w=w[keep])

        self.omega = float(np.clip(c[0], -self.max_omega, self.max_omega))
        self.theta_last = float(c[1])
        self.res_std = float(np.std(th - np.polyval(c, tau)))
        self.ready = True

    def predict(self, t_ahead):
        if not self.ready or self.theta_last is None:
            return None
        return self.theta_last + self.omega * t_ahead

    def fire_quality(self, min_span, max_resid):
        if not self.ready:
            return False, "窗口未建立"
        if self.span < min_span:
            return False, f"窗口仅 {self.span:.2f}s"
        if self.res_std > max_resid:
            return False, f"残差 {math.degrees(self.res_std):.1f}° 偏大"
        if abs(self.omega) > self.max_omega:
            return False, f"ω={math.degrees(self.omega):.0f}°/s 超限"
        return True, "ok"

class AutoFire(AimSolver):
    def __init__(self, args):
        super().__init__(args)

        self._base = dict(
            arrive_tol=args.arrive_tol,
            arrive_frames=args.arrive_frames,
            fire_interval=args.fire_interval,
            confirm_timeout=args.confirm_timeout,
            rearm_timeout=args.rearm_timeout,
            bias_gain=args.bias_gain,
            gimbal_lag=args.gimbal_lag,
            lead=args.lead,
        )
        self.cur_mode = args.mode
        self.mode_pending = None
        self.stage_switch_until = 0.0
        self.switch_no = 0

        self.moving = args.mode in ("small", "big")
        self._apply_mode_params(args.mode)
        if self.moving:
            self.get_logger().info(
                f"转动靶自适应参数：到位 {args.arrive_tol}°/连续 {args.arrive_frames} 帧 | "
                f"冷却 {args.fire_interval}s | 确认 {args.confirm_timeout}s | "
                f"云台滞后前馈 {args.gimbal_lag}s（执行滞后由偏差补偿自学习）")

        self.stage = -1
        self.stage_hits = 0
        self.target_states = []
        self.target_angles = []
        self.truth_speed = None
        self.truth_hub = None

        self.predictor = AnglePredictor(
            window=args.pred_window,
            jump_tol=math.radians(args.vis_jump_tol))
        self.omega_src = "-"
        self.last_calib_log = 0.0
        self.vis_lost_t = None
        if RuneState is not None:
            self.create_subscription(RuneState, "/rune/state", self.on_state, 10)
        else:
            self.get_logger().error(
                "未找到 RuneState 消息：无法做命中确认！闭环会退化为定时开火，请检查环境。")

        self.phase = "SEEK"
        self.done = False
        self.arrive_count = 0
        self.last_aim_key = None
        self.t_aim_start = 0.0
        self.t_next_allow = 0.0
        self.fire_until = 0.0
        self.t_fire_start = 0.0
        self.hits_at_fire = 0
        self.active_at_fire = 0
        self.vis_n_active = 0
        self.vis_active_at_fire = 0
        self.t_confirm_start = 0.0
        self.fired_key = None
        self.after_hit = False
        self.t_hit = 0.0
        self.last_guard_log = 0.0
        self.miss_count = 0
        self.last_log = 0.0
        self.last_ammo_warn = 0.0
        self.t_start = None

        self.bias_yaw = 0.0
        self.bias_pitch = 0.0
        self.bias_lim = math.radians(10.0)
        self.bias_log = 0.0
        self.age_src = "-"
        self.last_age = 0.0
        self.last_d = 0.0
        self.ammo_before = None
        self.t_enable = 0.0
        self.shots_target = 0
        self.t_target_start = 0.0
        self.last_target_key = None
        self.t_shot_stat = {}
        self.gate_log = 0.0
        self.ammo_cut = (not args.no_ammo_cut)
        self.no_bias = args.no_bias

        self.t_key_start = 0.0
        self.aim_offset = 0.0
        self.force_shots = 0
        self.t_force_next = 0.0
        self.t_none_start = None
        self.last_none_log = 0.0

        self.round_seen = None
        self.round_pending = None
        self.round_no = 0
        self.round_hold_until = 0.0
        self.round_full_at = None
        self.round_log = 0.0
        self.prev_active = 0
        self.low_active_cnt = 0
        self.total_shots = 0
        self.total_hits = 0
        self.active_peak = 0
        self.prev_state_active = 0

        self.get_logger().info(
            f"闭环就绪（{args.team}方 / 模式={args.mode}）| 到位阈值={args.arrive_tol}° "
            f"连续{args.arrive_frames}帧 | 开火脉冲={args.fire_pulse}s "
            f"间隔={args.fire_interval}s | 确认超时={args.confirm_timeout}s "
            f"| 提前量={'开' if args.lead else '关'} | 偏差补偿="
            f"{'关' if args.no_bias else '开'} | 出膛即停="
            f"{'开' if (not args.no_ammo_cut) else '关'}")
        self.get_logger().info(
            "阶段自适应已开启：以 /rune/state.mode 为准，仿真切阶段后自动换策略；"
            "--mode 只是首帧之前的初值。必要时 /sim/reset 复位补弹。")
        if args.lead and not self.moving:
            self.get_logger().warn(
                "--lead 已开启：**固定靶请务必关闭**。角速度估计受像素噪声污染"
                "（1px≈3.1°/s，阈值仅 0.05rad/s），固定靶上会间歇触发提前量，"
                "3m 距离即引入 0.75~2.5° 随机偏移，表现为「同一角度一发中一发不中」。"
                "仅小/大能量机关阶段才需要。")

    def _apply_mode_params(self, mode: str):
        a = self.args
        b = self._base
        self.moving = mode in ("small", "big")
        a.mode = mode

        a.arrive_tol = b["arrive_tol"]
        a.arrive_frames = b["arrive_frames"]
        a.fire_interval = b["fire_interval"]
        a.confirm_timeout = b["confirm_timeout"]
        a.rearm_timeout = b["rearm_timeout"]
        a.bias_gain = b["bias_gain"]
        a.gimbal_lag = b["gimbal_lag"]
        a.lead = b["lead"]

        if not self.moving:
            return

        a.lead = False
        if abs(a.gimbal_lag - 0.08) < 1e-9:
            a.gimbal_lag = 0.0
        if abs(a.arrive_tol - 1.0) < 1e-9:
            a.arrive_tol = 1.4
        if a.arrive_frames == 5:
            a.arrive_frames = 2
        if abs(a.bias_gain - 0.08) < 1e-9:
            a.bias_gain = 0.18
        if abs(a.fire_interval - 0.7) < 1e-9:
            a.fire_interval = 0.45
        if abs(a.confirm_timeout - 1.2) < 1e-9:
            a.confirm_timeout = 0.8
        if abs(a.rearm_timeout - 1.5) < 1e-9:
            a.rearm_timeout = 1.0

    def _switch_mode(self, mode: str, now: float):
        old = self.cur_mode
        shots = sum(v[0] for v in self.t_shot_stat.values())
        hits = sum(v[1] for v in self.t_shot_stat.values())
        if shots and not self.done:
            self.total_shots += shots
            self.total_hits += hits
            self.get_logger().info(
                f"========== [阶段小结] {old}：本阶段末轮 {shots} 发 / {hits} 中"
                f"（{100.0 * hits / shots:.0f}%）| 累计 {self.total_shots} 发 / "
                f"{self.total_hits} 中 ==========")

        self.cur_mode = mode
        self.switch_no += 1
        self._apply_mode_params(mode)

        self.done = False
        self.phase = "SEEK"
        self.arrive_count = 0
        self.after_hit = False
        self.fired_key = None

        self.predictor.reset()
        self.bias_yaw = 0.0
        self.bias_pitch = 0.0
        self.bias_lim = math.radians(10.0)

        self.last_target_key = None
        self.last_aim_key = None
        self.t_key_start = now
        self.t_aim_start = now
        self.t_next_allow = 0.0
        self.t_force_next = 0.0
        self.force_shots = 0
        self.aim_offset = 0.0
        self.miss_count = 0
        self.shots_target = 0
        self.t_target_start = now
        self.t_shot_stat = {}
        self.vis_lost_t = None
        self.t_none_start = None
        self.ammo_before = None

        self.round_seen = None
        self.round_pending = None
        self.round_no = 0
        self.round_hold_until = 0.0
        self.round_full_at = None
        self.round_log = 0.0
        self.prev_active = 0
        self.low_active_cnt = 0
        self.active_peak = 0
        self.prev_state_active = 0
        self.stage_hits = 0

        self.target_states = []
        self.target_angles = []
        self.stage_switch_until = now + 1.5

        self.get_logger().info(
            f"========== [阶段切换] {old} → {mode}（第 {self.switch_no} 次）| "
            f"{'转动靶：视觉预测 + 偏差补偿' if self.moving else '固定靶：视觉 + 真值兜底'}"
            f" | 到位 {self.args.arrive_tol}°/{self.args.arrive_frames} 帧"
            f" | 冷却 {self.args.fire_interval}s"
            f" | 确认 {self.args.confirm_timeout}s ==========")

    def on_state(self, msg):
        m = ""
        try:
            m = str(msg.mode).strip().lower()
        except Exception:
            m = ""
        if m not in MODE_ORDER:
            try:
                m = STAGE_MODE.get(int(msg.stage), "")
            except Exception:
                m = ""
        if m and m != self.cur_mode and m != self.mode_pending:
            self.mode_pending = m
        try:
            self.stage = int(msg.stage)
        except Exception:
            pass
        try:
            r = int(msg.round)
            if self.round_seen is None:
                self.round_seen = r
            elif r != self.round_seen:
                self.round_pending = (self.round_seen, r)
                self.round_seen = r
        except Exception:
            pass
        try:
            self.stage_hits = int(msg.stage_hits)
        except Exception:
            pass
        try:
            self.target_states = list(msg.target_states)
        except Exception:
            pass
        try:
            self.target_angles = [float(a) for a in msg.target_angles]
        except Exception:
            pass
        try:
            self.truth_speed = float(msg.speed)
        except Exception:
            pass
        try:
            self.truth_hub = float(msg.hub_angle)
        except Exception:
            pass

        n = self._n_active()
        if n > self.prev_state_active and self.fired_key is not None:
            st = self.t_shot_stat.setdefault(self.fired_key, [0, 0])
            st[1] += 1
        self.prev_state_active = n

    def _track(self, ang, t_flight):
        if not self.moving:
            super()._track(ang, t_flight)
            self.omega_src = "视觉差分"
            return

        now = time.time()
        status = self.predictor.push(now, ang)
        self.omega = self.predictor.omega if self.predictor.ready else 0.0
        self.omega_src = "视觉拟合"
        self.t_prev = now
        self.theta_prev = ang

        if status == "switch" and now - self.last_calib_log > 1.0:
            self.last_calib_log = now
            self.get_logger().info(
                f"[换靶平滑] 角度跳变≈k×72°，判为刚体换靶：历史整体平移、ω 直接沿用"
                f"（第 {self.predictor.switch_count} 次，无需重新预热）")
        elif status == "reset" and now - self.last_calib_log > 1.0:
            self.last_calib_log = now
            self.get_logger().info(
                f"[视觉预测] 角度跳变 >{self.args.vis_jump_tol:.0f}° 且非 72° 整数倍，"
                f"判定认错/异常 → 重置拟合窗口（偏差补偿同步归零）")
            self.bias_yaw = 0.0
            self.bias_pitch = 0.0

        if self.predictor.ready and now - self.last_calib_log > 2.0:
            self.last_calib_log = now
            self.get_logger().info(
                f"[视觉预测] ω={math.degrees(self.predictor.omega):+.1f}°/s "
                f"样本={len(self.predictor.tau)}帧/{self.predictor.span:.2f}s "
                f"残差={math.degrees(self.predictor.res_std):.2f}° "
                f"时延={self.last_age * 1000:.0f}ms({self.age_src}) "
                f"→ 前瞻={self.last_d * 1000:.0f}ms（纯视觉，未读仿真）")

    def _frame_age(self, msg) -> float:
        try:
            st = msg.header.stamp
            stamp = float(st.sec) + float(st.nanosec) * 1e-9
            if stamp > 0.0:
                age = self.get_clock().now().nanoseconds * 1e-9 - stamp
                if 0.0 <= age <= 0.15:
                    self.age_src = "实测"
                    return age
        except Exception:
            pass
        self.age_src = "回退"
        return float(self.args.vis_latency)

    def _ammo(self):
        try:
            v = getattr(self.gimbal, "bullet_count", None)
            return int(v)
        except Exception:
            return None

    def _update_bias(self, sol_yaw, sol_pitch, now=0.0):
        if self.no_bias or not self.moving or self.gimbal is None:
            self.bias_yaw = 0.0
            self.bias_pitch = 0.0
            return

        omega = float(self.predictor.omega)
        if abs(omega) < math.radians(6.0):
            self.bias_yaw *= 0.97
            self.bias_pitch *= 0.97
            return

        lim = max(math.radians(self.args.bias_limit),
                  min(math.radians(35.0), abs(omega) * 0.35))
        self.bias_lim = lim
        ey = angdiff(sol_yaw, float(self.gimbal.yaw))
        ep = float(sol_pitch) - float(self.gimbal.pitch)
        g = self.args.bias_gain
        self.bias_yaw = max(-lim, min(lim, self.bias_yaw + g * ey))
        self.bias_pitch = max(-0.7 * lim, min(0.7 * lim, self.bias_pitch + g * ep))

        if abs(self.bias_yaw) > lim * 0.98 and now - self.bias_log > 2.0:
            self.bias_log = now
            self.get_logger().warn(
                f"[偏差饱和] bias_yaw 顶到 {math.degrees(self.bias_yaw):+.1f}°"
                f"（限幅 {math.degrees(lim):.1f}°，ω={math.degrees(omega):+.0f}°/s）"
                f"—— 云台跟随滞后超出估计，开火会被到位判据拖慢")

    def _cmd(self, yaw, pitch):
        if not self.moving or self.no_bias:
            return yaw, pitch
        y = max(-YAW_LIMIT, min(YAW_LIMIT, yaw + self.bias_yaw))
        p = max(PITCH_MIN, min(PITCH_MAX, pitch + self.bias_pitch))
        return y, p

    def _fire_ok(self, now):
        if not self.moving:
            return True
        pf = self.predictor
        resid_lim = math.radians(self.args.pred_max_resid)

        if (pf.ready
                and pf.span >= self.args.pred_min_span
                and pf.res_std <= resid_lim
                and abs(pf.omega) <= pf.max_omega):
            return True

        if (pf.ready
                and pf.span >= self.args.pred_min_span * 0.5
                and pf.res_std <= resid_lim * 1.6):
            if now - self.gate_log > 2.0:
                self.gate_log = now
                self.get_logger().info(
                    f"[门限] 精度打折（窗口 {pf.span:.2f}s / 残差 "
                    f"{math.degrees(pf.res_std):.1f}°）→ 仍放行")
            return True

        limit = self.args.gate_grace if pf.ready else self.args.gate_grace * 2.0
        waited = now - self.t_key_start
        if waited > limit:
            if now - self.gate_log > 1.5:
                self.gate_log = now
                self.get_logger().warn(
                    f"[门限降级] 已等 {waited:.1f}s 仍未建立可信拟合 "
                    f"（ready={pf.ready} 窗口 {pf.span:.2f}s 残差 "
                    f"{math.degrees(pf.res_std):.1f}°）→ 放行，请查视觉")
            return True

        if now - self.gate_log > 1.5:
            self.gate_log = now
            self.get_logger().warn(
                f"[门限] 预测器未就绪（ready={pf.ready} 窗口 {pf.span:.2f}s "
                f"残差 {math.degrees(pf.res_std):.1f}°）→ 暂不开火，最多等 "
                f"{limit:.1f}s")
        return False

    def _pending_idx(self):
        for i, s in enumerate(self.target_states):
            if int(s) == 1:
                return i
        return None

    def _solve_angle(self, ang):
        axis = self._pitch_axis_world()
        yaw_cmd, pitch_cmd = float(self.gimbal.yaw), float(self.gimbal.pitch)
        t_flight = 0.0
        for _ in range(3):
            tgt = np.array([TARGET_R * math.cos(ang), self.site["plane_y"],
                            TARGET_AXIS_Z + TARGET_R * math.sin(ang)])
            R_cmd = self._rot(yaw_cmd, pitch_cmd)
            p_muz = R_cmd @ np.array(MUZ_LOCAL) + axis
            t_flight = flight_time(p_muz, tgt, pitch_cmd, self.speed)
            yaw_cmd, pitch_cmd = solve_ballistic(p_muz, tgt, self.speed)

        yaw_cmd = max(-YAW_LIMIT, min(YAW_LIMIT, yaw_cmd))
        pitch_cmd = max(PITCH_MIN, min(PITCH_MAX, pitch_cmd))
        return yaw_cmd, pitch_cmd, t_flight

    def _acquire_target(self, msg, now, age):
        pend_idx = self._pending_idx()
        truth_ang = None
        if pend_idx is not None and pend_idx < len(self.target_angles):
            truth_ang = float(self.target_angles[pend_idx])
        key = pend_idx

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        _, _, dets = self.detector.process(frame)
        self.vis_n_active = sum(1 for d in dets if d.get("state") == "active")
        target = next((d for d in dets if d["state"] == "pending"), None)

        vis_ang = None
        yaw = pitch = None
        if target is not None:
            yaw, pitch, tgt, dst = self.solve(target)
            if yaw is None:
                target = None
            else:
                vis_ang = math.atan2(float(tgt[2]) - TARGET_AXIS_Z, float(tgt[0]))

        if not self.moving:
            return self._acquire_static(target, vis_ang, yaw, pitch,
                                        truth_ang, key, now)
        return self._acquire_moving(target, vis_ang, yaw, pitch, key, now, age)

    def _acquire_static(self, target, vis_ang, yaw, pitch, truth_ang, key, now):
        if target is not None and truth_ang is not None:
            d_ang = abs(angdiff(vis_ang, truth_ang))
            if d_ang > math.radians(self.args.vision_trust_tol):
                if now - self.last_guard_log > 1.0:
                    self.get_logger().warn(
                        f"[换靶校验] 视觉靶 {math.degrees(vis_ang):+.1f}° 与真值 pending "
                        f"{math.degrees(truth_ang):+.1f}° 相差 {math.degrees(d_ang):.1f}°，"
                        f"判定视觉认的是旧靶 → 改用真值")
                    self.last_guard_log = now
                target = None

        if target is not None:
            k = key if key is not None else int(round(math.degrees(vis_ang) / 36.0))
            return yaw, pitch, k, "视觉"

        if truth_ang is not None:
            yaw, pitch, _ = self._solve_angle(truth_ang)
            if now - self.last_guard_log > 1.0:
                self.get_logger().warn(
                    f"[兜底] 视觉未认出 pending，改用真值角 {math.degrees(truth_ang):+.1f}°")
                self.last_guard_log = now
            return yaw, pitch, key, "真值兜底"

        return None

    def _acquire_moving(self, target, vis_ang, yaw, pitch, key, now, age):
        if target is not None:
            self.vis_lost_t = None
            _, _, tf = self._solve_angle(vis_ang)
            if self.predictor.ready:
                d = tf + self.args.gimbal_lag + age
                ang_pred = self.predictor.predict(d)
                self.last_d = d
                if ang_pred is not None:
                    yaw, pitch, _ = self._solve_angle(ang_pred)
            return yaw, pitch, key, "视觉预测"

        if self.vis_lost_t is None:
            self.vis_lost_t = now
        lost = now - self.vis_lost_t

        if self.after_hit and self.fired_key is not None \
                and self._target_active(self.fired_key):
            if now - self.last_guard_log > 1.0:
                self.last_guard_log = now
                self.get_logger().info(
                    f"[外推冻结] 靶 {self.fired_key} 已 active，停止转动外推保持姿态")
            return None

        if self.predictor.ready and lost < self.args.vis_lost_hold:
            _, _, tf = self._solve_angle(self.predictor.theta_last)
            d = min(lost, self.args.vis_lost_max) + age + tf + self.args.gimbal_lag
            ang_pred = self.predictor.predict(d)
            self.last_d = d
            if ang_pred is not None:
                yaw, pitch, _ = self._solve_angle(ang_pred)
            return yaw, pitch, key, "视觉外推"

        if now - self.last_guard_log > 1.0:
            self.get_logger().warn(
                f"[视觉丢失] 已 {lost:.1f}s 未识别到 pending 靶（阈值 "
                f"{self.args.vis_lost_hold}s）→ 保持姿态不开火。"
                f"请检查相机画面/靶子灯效，而不是靠仿真真值凑")
            self.last_guard_log = now
        return None

    def _target_active(self, key) -> bool:
        if key is None or key >= len(self.target_states):
            return False
        try:
            return int(self.target_states[key]) == 2
        except Exception:
            return False

    def _n_active(self) -> int:
        return sum(1 for s in self.target_states if int(s) == 2)

    def _completed(self, now: float) -> bool:
        if now < self.stage_switch_until:
            return False
        full = (self._n_active() >= self.args.max_hits) if self.target_states \
            else (self.stage_hits >= self.args.max_hits)
        if not full:
            self.round_full_at = None
            return False
        if self.round_full_at is None:
            self.round_full_at = now
        if self.args.max_rounds > 0 and self.round_no + 1 >= self.args.max_rounds:
            return True
        return (now - self.round_full_at) > self.args.round_wait

    def _check_round(self, now: float):
        switched = None
        if self.round_pending is not None:
            old, new = self.round_pending
            self.round_pending = None
            switched = f"round {old}→{new}"
        elif self.round_seen is None:
            cur = self._n_active()
            if self.prev_active >= self.args.max_hits and cur <= 1:
                self.low_active_cnt += 1
                if self.low_active_cnt >= 2:
                    self.low_active_cnt = 0
                    switched = f"active {self.prev_active}→{cur}"
            else:
                self.low_active_cnt = 0
        self.active_peak = max(self.active_peak, self._n_active())
        if switched:
            self._on_round_switch(now, switched)
        self.prev_active = self._n_active()

    def _on_round_switch(self, now: float, why: str):
        self.round_no += 1
        shots = sum(v[0] for v in self.t_shot_stat.values())
        hits = max(sum(v[1] for v in self.t_shot_stat.values()), self.active_peak)
        hits = min(hits, shots) if shots else hits
        rate = f"，单发命中率 {100.0 * hits / shots:.0f}%" if shots else ""
        self.total_shots += shots
        self.total_hits += hits
        self.get_logger().info(
            f"========== [轮次] 第 {self.round_no} 轮结束（{why}）："
            f"{shots} 发 / {hits} 中{rate} | 累计 {self.total_shots} 发 / "
            f"{self.total_hits} 中 ==========")

        if self.args.max_rounds > 0 and self.round_no >= self.args.max_rounds:
            self.done = True
            self.phase = "DONE"
            trate = 100.0 * self.total_hits / max(self.total_shots, 1)
            self.get_logger().info(
                f"========== [DONE] 已达 --max-rounds {self.args.max_rounds}，"
                f"共 {self.total_shots} 发 / {self.total_hits} 中，"
                f"单发命中率 {trate:.0f}% ==========")
            self._publish(self.gimbal.yaw, self.gimbal.pitch, False)
            return

        self.round_hold_until = now + self.args.round_hold
        self.round_full_at = None
        self.active_peak = 0
        self.round_log = 0.0
        self.t_shot_stat = {}
        self.shots_target = 0
        self.miss_count = 0
        self.force_shots = 0
        self.t_force_next = 0.0
        self.aim_offset = 0.0
        self.bias_yaw = 0.0
        self.bias_pitch = 0.0
        self.predictor.reset()
        self.after_hit = True
        self.t_hit = now
        self.fired_key = None
        self.last_target_key = None
        self.last_aim_key = None
        self.t_key_start = now
        self.phase = "SEEK"
        self.arrive_count = 0
        self.vis_lost_t = None
        self.get_logger().info(
            f"[轮次] 第 {self.round_no + 1} 轮开始 → 轮间静默 "
            f"{self.args.round_hold}s（复位预测器与偏差补偿，避开灯效残影）")

    def _publish(self, yaw, pitch, fire: bool):
        cmd = VisionToGimbal()
        cmd.mode = 2 if fire else 1
        cmd.yaw = float(yaw)
        cmd.pitch = float(pitch)
        self.pub.publish(cmd)

    def on_image(self, msg):
        if self.K is None or self.gimbal is None:
            return
        now = time.time()
        if self.t_start is None:
            self.t_start = now

        raw_ammo = getattr(self.gimbal, "bullet_count", "N/A")

        if self.mode_pending is not None:
            m = self.mode_pending
            self.mode_pending = None
            self._switch_mode(m, now)

        self._check_round(now)

        if not self.done and self._completed(now):
            self.done = True
            self.phase = "DONE"
            self.get_logger().info(
                f"========== [DONE] {self.args.mode} 阶段完成！"
                f"共 {self.round_no + 1} 轮 | stage_hits={self.stage_hits} "
                f"active={self._n_active()} ==========")
            for i, stt in enumerate(self.target_states):
                if int(stt) == 2 and i in self.t_shot_stat:
                    self.t_shot_stat[i][1] = max(self.t_shot_stat[i][1], 1)
            if self.t_shot_stat:
                total_shots = sum(v[0] for v in self.t_shot_stat.values())
                total_hits = sum(v[1] for v in self.t_shot_stat.values())
                items = sorted(self.t_shot_stat.items(),
                               key=lambda kv: (kv[0] is None, kv[0] if kv[0] else 0))
                detail = " ".join(
                    f"靶{k if k is not None else '?'}:{v[0]}发/{v[1]}中"
                    for k, v in items if v[0] > 0)
                self.total_shots += total_shots
                self.total_hits += total_hits
                rate = 100.0 * self.total_hits / max(self.total_shots, 1)
                self.get_logger().info(
                    f"========== [统计] 本轮 {total_shots} 发 / {total_hits} 中 | "
                    f"累计 {self.total_shots} 发 / {self.total_hits} 中，"
                    f"单发命中率 {rate:.0f}% | {detail} ==========")
        if self.done:
            self._publish(self.gimbal.yaw, self.gimbal.pitch, False)
            return

        age = self._frame_age(msg)
        self.last_age = age

        acquired = self._acquire_target(msg, now, age)
        if acquired is None:
            if self.t_none_start is None:
                self.t_none_start = now
            if self.phase != "SEEK":
                self.phase = "SEEK"
                self.arrive_count = 0
            self._publish(self.gimbal.yaw, self.gimbal.pitch, False)
            if now - self.t_none_start > 2.5 and now - self.last_none_log > 2.5:
                self.last_none_log = now
                if self._pending_idx() is None and self._n_active() < self.args.max_hits:
                    self.get_logger().error(
                        f"[卡住] 真值里没有 pending 靶，但只激活 {self._n_active()}/"
                        f"{self.args.max_hits} —— 阶段未完成却无靶可打。"
                        f"多半是上一发已打亮、状态延迟，或机关已超时熄灭；"
                        f"请查 /rune/state 的 target_states")
                else:
                    self.get_logger().warn(
                        f"[卡住] 已 {now - self.t_none_start:.1f}s 拿不到目标"
                        f"（真值 pending={self._pending_idx()}，视觉侧见 [视觉丢失] 日志）")
            self._maybe_log(now, "视觉/真值均无 pending，保持")
            return
        self.t_none_start = None

        yaw, pitch, cur_key, aim_source = acquired

        if cur_key != self.last_target_key:
            self.last_target_key = cur_key
            self.shots_target = 0
            self.t_target_start = now
            self.t_key_start = now
            self.force_shots = 0
            self.t_force_next = 0.0
            self.aim_offset = 0.0
            self.t_shot_stat.setdefault(cur_key, [0, 0])

        if self.moving and self.aim_offset:
            yaw = float(yaw) + self.aim_offset

        err_y = angdiff(float(yaw), float(self.gimbal.yaw))
        err_p = float(pitch) - float(self.gimbal.pitch)
        err_yaw, err_pit = abs(err_y), abs(err_p)

        self._update_bias(float(yaw), float(pitch), now)
        cy, cp = self._cmd(float(yaw), float(pitch))

        tol = math.radians(self.args.arrive_tol)

        last_gasp = self.moving and self._n_active() >= self.args.max_hits - 1
        if last_gasp:
            tol = max(tol, math.radians(min(3.0, self.args.arrive_tol * 2.0)))

        if self.moving:
            if cur_key != self.last_aim_key:
                self.last_aim_key = cur_key
                self.t_aim_start = now
            waited = now - self.t_aim_start
            if waited > 0.6:
                tol *= min(2.5, 1.0 + (waited - 0.6) / 1.0)

        arrived = err_yaw < tol and err_pit < tol

        stuck = False
        if (self.moving and cur_key is not None
                and now >= self.t_force_next
                and now - self.t_key_start > self.args.target_timeout):
            stuck = True
            tol_max = math.radians(4.5 if not last_gasp else 6.0)
            arrived = err_yaw < tol_max and err_pit < tol_max
            if arrived:
                self.arrive_count = max(self.arrive_count, self.args.arrive_frames)

        if now < self.round_hold_until:
            self.phase = "SEEK"
            self.arrive_count = 0
            self._publish(cy, cp, False)
            if now - self.round_log > 0.5:
                self.round_log = now
                self.get_logger().info(
                    f"[轮次] 轮间静默剩余 {self.round_hold_until - now:.2f}s，只跟随不开火")
            return

        if self.after_hit and self._after_hit_gate(now, cur_key, cy, cp):
            return

        if self.phase in ("SEEK", "AIM"):
            self.phase = "AIM"
            self.arrive_count = self.arrive_count + 1 if arrived else 0
            if (self.arrive_count >= self.args.arrive_frames
                    and now >= self.t_next_allow
                    and self._n_active() < self.args.max_hits
                    and (not self.moving or not self.target_states
                         or self._pending_idx() is not None)
                    and not self._target_active(cur_key)
                    and self.t_shot_stat.get(cur_key, [0, 0])[0]
                    < self.args.max_shots_per_target
                    and (True if stuck else self._fire_ok(now))):
                if stuck:
                    self.force_shots += 1
                    self.t_force_next = now + self.args.target_timeout
                    self.get_logger().warn(
                        f"[强打] key={cur_key} 已滞留 {now - self.t_key_start:.1f}s 未出弹"
                        f"→ 无视门限强制开火（累计 {self.force_shots} 次）"
                        f"| 指向误差=({math.degrees(err_yaw):.1f}°,"
                        f"{math.degrees(err_pit):.1f}°) offset="
                        f"{math.degrees(self.aim_offset):+.1f}°")
                self.phase = "FIRE"
                self.fire_until = now + self.args.fire_pulse
                self.t_fire_start = now
                self.t_enable = now
                self.t_aim_start = now
                self.hits_at_fire = self.stage_hits
                self.active_at_fire = self._n_active()
                self.vis_active_at_fire = self.vis_n_active
                self.ammo_before = self._ammo()
                if cur_key != self.fired_key:
                    self.miss_count = 0
                self.fired_key = cur_key
                self.after_hit = False
                self.shots_target += 1
                st = self.t_shot_stat.setdefault(cur_key, [0, 0])
                st[0] += 1
                self.get_logger().info(
                    f"[FIRE] 到位开火[{aim_source}] | 靶key={cur_key} 本靶第{self.shots_target}发 "
                    f"解算=({math.degrees(yaw):+.2f}°,{math.degrees(pitch):+.2f}°) "
                    f"指令=({math.degrees(cy):+.2f}°,{math.degrees(cp):+.2f}°) "
                    f"指向误差=({math.degrees(err_yaw):.2f}°,{math.degrees(err_pit):.2f}°) "
                    f"偏差=({math.degrees(self.bias_yaw):+.1f}°,{math.degrees(self.bias_pitch):+.1f}°) "
                    f"ω={math.degrees(self.omega):+.0f}°/s({self.omega_src}) "
                    f"age={age * 1000:.0f}ms d={self.last_d * 1000:.0f}ms "
                    f"active={self._n_active()}/5 (余弹={raw_ammo}，仅参考)")
            self._publish(cy, cp, False)

        elif self.phase == "FIRE":
            cur_ammo = self._ammo()
            if (self.ammo_cut and self.ammo_before is not None
                    and cur_ammo is not None and cur_ammo < self.ammo_before):
                self.phase = "CONFIRM"
                self.t_confirm_start = now
                self.t_next_allow = now + self.args.fire_interval
                self.get_logger().info(
                    f"[SHOT] 出膛确认 → 立即停火 | 靶key={self.fired_key} "
                    f"本靶第{self.shots_target}发 | 启用后 {(now - self.t_enable) * 1000:.0f}ms "
                    f"| 余弹 {self.ammo_before}→{cur_ammo} "
                    f"| 出膛时云台=({math.degrees(self.gimbal.yaw):+.2f}°,"
                    f"{math.degrees(self.gimbal.pitch):+.2f}°) "
                    f"解算=({math.degrees(yaw):+.2f}°,{math.degrees(pitch):+.2f}°)")
                self._publish(cy, cp, False)
                return

            if now - self.t_fire_start > max(1.0, self.args.fire_pulse * 3):
                self.phase = "CONFIRM"
                self.t_confirm_start = now
                self.t_next_allow = now + self.args.fire_interval
                self.get_logger().warn(
                    f"[保护] 开火脉冲已持续 {now - self.t_fire_start:.2f}s，"
                    f"远超设定 {self.args.fire_pulse}s → 强制停火（疑似丢帧）")
                self._publish(cy, cp, False)
                return

            hit_now = self._hit_confirmed()
            if hit_now:
                self.phase = "CONFIRM"
                self.t_confirm_start = now
                self.t_next_allow = now + self.args.fire_interval
                self.after_hit = True
                self.t_hit = now
                self.miss_count = 0
                self.get_logger().info(
                    f"[HIT] 脉冲期间命中 → 立即停火 | active "
                    f"{self.active_at_fire}→{self._n_active()} "
                    f"(启用后 {now - self.t_enable:.2f}s)")
                self._publish(cy, cp, False)
                return

            self._publish(cy, cp, True)
            if now >= self.fire_until:
                self.phase = "CONFIRM"
                self.t_confirm_start = now
                self.t_next_allow = now + self.args.fire_interval
                if self.ammo_cut and self.ammo_before is not None:
                    tail = "（未检测到余弹下降，出膛信号不可用，靠脉冲兜底）"
                else:
                    tail = "（余弹字段不可用，未启用出膛即停）"
                self.get_logger().info(
                    f"[FIRE] 停火，转入命中确认（脉冲 {self.args.fire_pulse}s 已发完）{tail}")

        elif self.phase == "CONFIRM":
            self._publish(cy, cp, False)
            hit = self._hit_confirmed()
            if hit:
                st = self.t_shot_stat.setdefault(self.fired_key, [0, 0])
                self.get_logger().info(
                    f"[HIT] 命中确认！active 真值 {self.active_at_fire}→{self._n_active()}"
                    f" / 视觉 {self.vis_active_at_fire}→{self.vis_n_active} —— 找下一靶 "
                    f"| 该靶耗弹 {st[0]} 发、用时 {now - self.t_target_start:.1f}s")
                self.phase = "SEEK"
                self.arrive_count = 0
                self.after_hit = True
                self.t_hit = now
                self.miss_count = 0
                self.get_logger().info(
                    f"[冷却] {self.args.fire_interval}s 内预瞄下一靶（视觉优先，异常时真值兜底），"
                    f"冷却结束且到位即开火")
            elif now - self.t_confirm_start > self.args.confirm_timeout:
                if self.fired_key is not None and self._target_active(self.fired_key):
                    st = self.t_shot_stat.setdefault(self.fired_key, [0, 0])
                    self.get_logger().info(
                        f"[HIT] 确认滞后修正：本靶 {self.fired_key} 已 active，"
                        f"判定为命中（confirm 超时但裁判状态已确认）→ 找下一靶 "
                        f"| 该靶耗弹 {st[0]} 发")
                    self.phase = "SEEK"
                    self.arrive_count = 0
                    self.after_hit = True
                    self.t_hit = now
                    self.miss_count = 0
                else:
                    self.miss_count += 1
                    if self.moving and self.miss_count >= 3:
                        step = math.radians(self.args.scan_step)
                        k = self.miss_count - 2
                        sign = 1.0 if k % 2 == 1 else -1.0
                        self.aim_offset = sign * step * math.ceil(k / 2.0)
                        self.aim_offset = max(-step * 3, min(step * 3, self.aim_offset))
                    self.get_logger().warn(
                        f"[MISS] {self.args.confirm_timeout}s 内未检测到命中，重新瞄准"
                        f"（该靶已连续 {self.miss_count} 次未中，累计 "
                        f"{self.t_shot_stat.get(self.fired_key, [0, 0])[0]} 发；补射仍走视觉路径；"
                        f"下一发瞄准偏移 {math.degrees(self.aim_offset):+.1f}°）")
                    if self.miss_count >= self.args.miss_limit:
                        self.get_logger().error(
                            f"[告警] key={self.fired_key} 已连续 {self.miss_count} 发未中。"
                            f"若该靶视觉靶心与实际位置有系统偏差，盲扫描也救不回来——"
                            f"请检查相机畸变/靶盘倾角，或临时提高 --scan-step 到 1.5")
                    self.phase = "AIM"
                    self.arrive_count = 0
                    self.after_hit = False
            self._maybe_log(now, f"CONFIRM 指向误差=({math.degrees(err_yaw):.2f}°,"
                                 f"{math.degrees(err_pit):.2f}°) "
                                 f"偏差=({math.degrees(self.bias_yaw):+.1f}°,"
                                 f"{math.degrees(self.bias_pitch):+.1f}°) "
                                 f"age={age * 1000:.0f}ms")

    def _hit_confirmed(self) -> bool:
        return (self.stage_hits > self.hits_at_fire
                or self._n_active() > self.active_at_fire
                or self.vis_n_active > self.vis_active_at_fire)

    def _after_hit_gate(self, now, cur_key, cy, cp) -> bool:
        same_target = (self.fired_key is not None and cur_key == self.fired_key)
        hit_but_lagging = (self.fired_key is not None
                           and self._target_active(self.fired_key))
        fired_n = (self.t_shot_stat.get(self.fired_key, [0, 0])[0]
                   if self.fired_key is not None else 0)
        if same_target and (hit_but_lagging
                            or fired_n >= self.args.max_shots_per_target):
            self.after_hit = True
            self.phase = "AIM"
            self.arrive_count = 0
            self._publish(float(self.gimbal.yaw), float(self.gimbal.pitch), False)
            self._maybe_log(
                now, f"同靶静默 key={cur_key}（已打 {fired_n} 发，"
                     f"active={hit_but_lagging}）→ 等换靶，不再补射")
            return True
        if same_target and now - self.t_hit >= self.args.rearm_timeout:
            self.after_hit = False
            return False
        if same_target or (now - self.t_hit) < self.args.after_hit_hold:
            self.phase = "AIM"
            self.arrive_count = 0
            self._publish(float(self.gimbal.yaw), float(self.gimbal.pitch), False)
            self._maybe_log(
                now, f"命中后静默({now - self.t_hit:.2f}s) key={cur_key}，先保持姿态不开火")
            return True
        self.after_hit = False
        return False

    def _maybe_log(self, now: float, extra: str):
        if now - self.last_log > 1.0:
            self.get_logger().info(
                f"[状态] phase={self.phase} hits={self.stage_hits} "
                f"active={self._n_active()}/5 用时={now - self.t_start:.1f}s "
                f"ω={math.degrees(self.omega):+.0f}°/s 偏差={math.degrees(self.bias_yaw):+.1f}° "
                f"(余弹={getattr(self.gimbal, 'bullet_count', '?')}，仅参考) | {extra}")
            self.last_log = now

def parse_args():
    p = argparse.ArgumentParser(description="任务④ 能量机关全自动闭环击打（四阶段通用，转动靶为纯视觉预测）")
    p.add_argument("--team", default="blue", choices=["blue", "red"])
    p.add_argument("--mode", default="fixed",
                   choices=["fixed", "random_fixed", "small", "big"],
                   help="初始阶段模式（仅首帧之前生效）：fixed 固定靶 / "
                        "random_fixed 随机固定靶 / small 小能量机关 / big 大能量机关。"
                        "运行中以 /rune/state.mode 为准自动切换，可一次启动跑完四阶段。"
                        "small/big 会自动启用纯视觉预测（无需手动加 --lead）")
    p.add_argument("--lead", action="store_true",
                   help="父类一阶提前量（固定靶有害，转动靶强制关闭）")
    p.add_argument("--vis-latency", type=float, default=0.05,
                   help="图像时延回退值(秒)，优先用 header.stamp 实测")
    p.add_argument("--no-bias", action="store_true",
                   help="关闭云台跟踪偏差补偿（默认开启，仅转动靶生效）")
    p.add_argument("--bias-gain", type=float, default=0.08,
                   help="偏差补偿增益(/帧)；转动靶自动提到 0.18")
    p.add_argument("--bias-limit", type=float, default=10.0,
                   help="偏差补偿下限幅(度)，转动靶实际限幅=max(该值,|ω|×0.35)硬顶35")
    p.add_argument("--pred-min-span", type=float, default=0.15,
                   help="理想拟合窗口(秒)，短于此只降精度不拦开火")
    p.add_argument("--pred-max-resid", type=float, default=2.5,
                   help="拟合残差标准差上限(度)，超过只降精度不拦开火")
    p.add_argument("--gate-grace", type=float, default=0.5,
                   help="预测器未就绪最多干等秒数，超时强制放行")
    p.add_argument("--no-ammo-cut", action="store_true",
                   help="关闭「余弹下降即停火」单发控制")
    p.add_argument("--no-ballistic", action="store_true",
                   help="关闭重力补偿，仅对比实验用")
    p.add_argument("--arrive-tol", type=float, default=1.0,
                   help="到位角误差阈值(度)")
    p.add_argument("--arrive-frames", type=int, default=5,
                   help="连续到位帧数才允许开火")
    p.add_argument("--fire-pulse", type=float, default=0.35,
                   help="mode=2 保持时长(秒)，命中会提前掐断")
    p.add_argument("--fire-interval", type=float, default=0.7,
                   help="发射冷却(秒)，两发之间最小间隔")
    p.add_argument("--confirm-timeout", type=float, default=1.2,
                   help="等待命中确认超时(秒)")
    p.add_argument("--vision-trust-tol", type=float, default=25.0,
                   help="视觉与真值角度差超该值(度)判为认错靶改用真值")
    p.add_argument("--vis-jump-tol", type=float, default=30.0,
                   help="视觉角帧间跳变超该值(度)判换靶/认错并重置拟合")
    p.add_argument("--pred-window", type=float, default=0.50,
                   help="转动靶视觉拟合窗口(秒)")
    p.add_argument("--gimbal-lag", type=float, default=0.08,
                   help="云台执行滞后显式前馈(秒)，转动靶自动置 0 改自学习")
    p.add_argument("--vis-lost-hold", type=float, default=2.0,
                   help="视觉丢失后外推续瞄时长(秒)，超过保持姿态不开火")
    p.add_argument("--vis-lost-max", type=float, default=0.15,
                   help="视觉丢失外推时已过时长上限(秒)，防止 ω×lost 把云台带飞")
    p.add_argument("--max-shots-per-target", type=int, default=3,
                   help="同一靶最多开火次数，达到即视为已处理，杜绝裁判滞后导致的多打")
    p.add_argument("--target-timeout", type=float, default=3.0,
                   help="同靶滞留超时(秒)强制开火的兜底")
    p.add_argument("--scan-step", type=float, default=0.8,
                   help="连续未中后盲扫描步长(度)，最多 ±3 档")
    p.add_argument("--miss-limit", type=int, default=5,
                   help="单靶连续未中告警阈值")
    p.add_argument("--rearm-timeout", type=float, default=1.5,
                   help="命中后等待换靶最长时间(秒)，超时允许重打")
    p.add_argument("--after-hit-hold", type=float, default=0.25,
                   help="命中后强制静默时长(秒)")
    p.add_argument("--max-hits", type=int, default=5,
                   help="本阶段靶数")
    p.add_argument("--round-hold", type=float, default=0.35,
                   help="轮间静默时长(秒)，避开灯效残影")
    p.add_argument("--round-wait", type=float, default=4.0,
                   help="一轮打满后等多久无新一轮就收工(秒)")
    p.add_argument("--max-rounds", type=int, default=0,
                   help="最多打几轮，0=不限")
    return p.parse_args()

def main():
    args = parse_args()
    if args.no_ballistic:
        import aim_solver
        aim_solver.GRAVITY = 0.0
    rclpy.init()
    node = AutoFire(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
