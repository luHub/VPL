import json
import math
import os
import matplotlib.pyplot as plt
import numpy as np

MOTOR_STATE_PATH = os.path.join(os.path.dirname(__file__), "vpl_node3_motor_memory.json")

class VPLRoboticsEmbodiment:
    """Swarm Node 3: Self-Improving 2-Link IK Robotic Arm & Rover with Online Reward Learning."""
    def __init__(self, code_forge=None):
        self.code_forge = code_forge

        # 2-Link Robotic Arm state (anchored at origin 0, 0; max reach = 2.10)
        self.l1 = 1.15
        self.l2 = 0.95
        self.theta1 = 0.65
        self.theta2 = -0.55
        self.gripper_closed = False

        # Autonomous Rover state
        self.rover_x = -1.2
        self.rover_y = -1.1
        self.rover_heading = 0.4
        self.rover_speed = 0.0

        # Target Beacon & Online Motor Learning State
        self.target_x = 1.15
        self.target_y = 0.85
        self.captures = 0
        self.precision = 0.15  # Grows 0.15 -> 0.98 as the arm learns from captures & generations
        self.motor_W = np.zeros((2, 8), dtype=float)
        self.skill_scores: dict[str, float] = {}
        self._prev_ee_dist = math.hypot(self.target_x, self.target_y)
        self._current_skill_file = ""
        self._load_motor_memory()

        self.active_skill_name = "DIRECT_PHASOR"
        self.last_reflex_msg = f"ARM ONLINE (PRECISION {int(self.precision*100)}%)"
        self._step_counter = 0

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(6.4, 6.2))
        self.fig.patch.set_facecolor("#0d1117")
        if self.fig.canvas.manager:
            self.fig.canvas.manager.set_window_title("VPL Swarm Node 3 — Self-Learning 2D Robotic Arm & Rover")
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _load_motor_memory(self):
        if os.path.exists(MOTOR_STATE_PATH):
            try:
                with open(MOTOR_STATE_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.captures = int(data.get("captures", 0))
                self.precision = float(np.clip(data.get("precision", 0.15), 0.15, 0.98))
                w = np.array(data.get("motor_W", np.zeros((2, 8))), dtype=float)
                if w.shape == (2, 8):
                    self.motor_W = w
                self.skill_scores = dict(data.get("skill_scores", {}))
            except Exception:
                pass

    def _save_motor_memory(self):
        try:
            with open(MOTOR_STATE_PATH, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "captures": self.captures,
                        "precision": round(self.precision, 4),
                        "motor_W": np.round(self.motor_W, 5).tolist(),
                        "skill_scores": {k: round(v, 3) for k, v in self.skill_scores.items()},
                    },
                    f,
                    indent=2,
                )
        except Exception:
            pass

    def _on_click(self, event):
        if event.inaxes == self.ax and event.xdata is not None and event.ydata is not None:
            self.target_x = float(np.clip(event.xdata, -2.0, 2.0))
            self.target_y = float(np.clip(event.ydata, -2.0, 2.0))
            self._prev_ee_dist = math.hypot(self.target_x, self.target_y)
            self.last_reflex_msg = f"NEW TARGET SET ({self.target_x:.2f}, {self.target_y:.2f})"

    def _apply_ast_skill_filter(self, vec: np.ndarray) -> np.ndarray:
        """Selects the highest-scoring Worker 3 AST skill via greedy/epsilon exploration."""
        if self.code_forge is None or not self.code_forge.verified_skills:
            self.active_skill_name = "DIRECT_PHASOR"
            return vec

        skills = self.code_forge.verified_skills
        if np.random.random() < 0.15:
            chosen_file = skills[-1]
        else:
            chosen_file = max(skills, key=lambda fn: self.skill_scores.get(fn, 0.5))

        topic = chosen_file.replace("vpl_skill_", "").replace(".py", "").upper()
        ok, _, out_dict = self.code_forge.invoke_skill(topic, vec)
        if ok and out_dict and "output" in out_dict:
            self.active_skill_name = f"AST:{topic}"
            self._current_skill_file = chosen_file
            transformed = np.array(out_dict["output"][:8], dtype=float)
            return 0.55 * vec + 0.45 * np.clip(transformed, -1.5, 1.5)
        self._current_skill_file = ""
        return vec

    def _solve_2link_ik(self, tx: float, ty: float) -> tuple[float, float] | None:
        dist = math.hypot(tx, ty)
        max_reach = self.l1 + self.l2 - 0.03
        min_reach = abs(self.l1 - self.l2) + 0.03
        if dist > max_reach or dist < min_reach:
            return None

        cos_t2 = (tx * tx + ty * ty - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2)
        cos_t2 = max(-1.0, min(1.0, cos_t2))
        t2 = -math.acos(cos_t2)
        k1 = self.l1 + self.l2 * math.cos(t2)
        k2 = self.l2 * math.sin(t2)
        t1 = math.atan2(ty, tx) - math.atan2(k2, k1)
        return t1, t2
    def step_physics(
        self,
        sensor_vec: np.ndarray,
        w1_out: np.ndarray,
        heard_word: str = "",
        inferred_txt: str = "",
    ) -> tuple[np.ndarray, str | None]:
        self._step_counter += 1
        self._current_skill_file = ""
        drive_vec = self._apply_ast_skill_filter(0.65 * w1_out + 0.35 * sensor_vec)
        neural_energy = float(np.linalg.norm(drive_vec))

        # Learned motor correction vector from motor_W
        learned_bias = np.tanh(self.motor_W @ drive_vec[:8]) * 0.25

        # 1. Self-Improving 2-Link Robotic Arm Control
        ik_angles = self._solve_2link_ik(self.target_x, self.target_y)
        if ik_angles is not None:
            goal_t1, goal_t2 = ik_angles
            tremor_scale = 0.22 * (1.0 - 0.85 * self.precision)
            mod_t1 = tremor_scale * float(np.tanh(drive_vec[0] - drive_vec[1])) + float(learned_bias[0])
            mod_t2 = tremor_scale * float(np.tanh(drive_vec[2] - drive_vec[3])) + float(learned_bias[1])
            gain = min(0.38, 0.08 + 0.22 * self.precision + 0.06 * neural_energy)
            self.theta1 += gain * ((goal_t1 + mod_t1) - self.theta1)
            self.theta2 += gain * ((goal_t2 + mod_t2) - self.theta2)
        else:
            sweep_phase = self._step_counter * (0.045 + 0.03 * self.precision)
            scan_t1 = 1.15 * math.sin(sweep_phase) + 0.45 * float(np.tanh(drive_vec[0] - drive_vec[1]))
            scan_t2 = 0.95 * math.cos(sweep_phase * 1.3) + 0.45 * float(np.tanh(drive_vec[2] - drive_vec[3]))
            self.theta1 += 0.12 * (scan_t1 - self.theta1)
            self.theta2 += 0.12 * (scan_t2 - self.theta2)

        elbow_x = self.l1 * math.cos(self.theta1)
        elbow_y = self.l1 * math.sin(self.theta1)
        ee_x = elbow_x + self.l2 * math.cos(self.theta1 + self.theta2)
        ee_y = elbow_y + self.l2 * math.sin(self.theta1 + self.theta2)
        ee_dist = math.hypot(self.target_x - ee_x, self.target_y - ee_y)

        # Online Reward-Modulated Hebbian Update on motor_W
        progress = self._prev_ee_dist - ee_dist
        self._prev_ee_dist = ee_dist
        if ik_angles is not None and abs(progress) > 1e-4:
            err_vec = np.array([ik_angles[0] - self.theta1, ik_angles[1] - self.theta2])
            self.motor_W = np.clip(
                0.995 * self.motor_W + 0.035 * np.sign(progress) * np.outer(err_vec, drive_vec[:8]),
                -1.2,
                1.2,
            )

        if ee_dist < 0.35 or drive_vec[4] > 0.60 or bool(heard_word):
            self.gripper_closed = True
        elif drive_vec[5] > 0.55 or ee_dist > 0.55:
            self.gripper_closed = False

        # 2. Steer Autonomous Rover (speed & accuracy scale with precision)
        dx = self.target_x - self.rover_x
        dy = self.target_y - self.rover_y
        dist_to_target = math.hypot(dx, dy)
        desired_angle = math.atan2(dy, dx)
        angle_diff = (desired_angle - self.rover_heading + math.pi) % (2 * math.pi) - math.pi

        phasor_turn = (0.24 * (1.0 - 0.75 * self.precision)) * float(np.tanh(drive_vec[6] - drive_vec[7]))
        self.rover_heading += (0.14 + 0.12 * self.precision) * angle_diff + phasor_turn
        self.rover_speed = min(0.10, 0.022 + 0.035 * self.precision + 0.025 * neural_energy)

        self.rover_x = float(np.clip(self.rover_x + self.rover_speed * math.cos(self.rover_heading), -2.05, 2.05))
        self.rover_y = float(np.clip(self.rover_y + self.rover_speed * math.sin(self.rover_heading), -2.05, 2.05))

        if heard_word:
            self.last_reflex_msg = f"VOICE '{heard_word}' -> ARM (PREC {int(self.precision*100)}%)"
        elif inferred_txt:
            self.last_reflex_msg = f"RULE: {inferred_txt[:28]} (PREC {int(self.precision*100)}%)"

        # 3. Check Target Capture -> Boost Precision, Reward Active AST Skill & Save Motor Memory
        tactile_feedback = np.zeros(8)
        reflex_event = None

        if ee_dist < 0.24 or dist_to_target < 0.24:
            actor = "ARM_GRIP" if ee_dist <= dist_to_target else "ROVER"
            self.captures += 1
            self.precision = min(0.98, self.precision + 0.045)
            if self._current_skill_file:
                prev_s = self.skill_scores.get(self._current_skill_file, 0.5)
                self.skill_scores[self._current_skill_file] = min(2.0, prev_s + 0.15)
            self._save_motor_memory()

            rng = np.random.default_rng(self.captures * 7919 + self._step_counter)
            self.target_x = float(rng.uniform(-1.75, 1.75))
            self.target_y = float(rng.uniform(-1.75, 1.75))
            self._prev_ee_dist = math.hypot(self.target_x, self.target_y)
            tactile_feedback = np.array([1.1, 0.9, 1.2, 0.8, 1.0, 0.7, 0.9, 1.1])
            reflex_event = f"{actor}_CAPTURED_#{self.captures}"
            self.last_reflex_msg = f"{actor} CAPTURE #{self.captures} | PRECISION {int(self.precision*100)}%"

        return tactile_feedback, reflex_event

    def render(self, generation: int = 1, fitness: float = 0.0):
        gen_floor = min(0.90, 0.15 + 0.08 * max(0, generation - 1))
        if gen_floor > self.precision:
            self.precision = gen_floor

        self.ax.clear()
        self.ax.set_facecolor("#161b22")
        self.ax.set_xlim(-2.3, 2.3)
        self.ax.set_ylim(-2.3, 2.3)
        self.ax.grid(True, color="#30363d", linestyle="--", linewidth=0.5)

        reach_circle = plt.Circle((0.0, 0.0), self.l1 + self.l2, color="#30363d", fill=False, linestyle=":", linewidth=1.0)
        self.ax.add_patch(reach_circle)

        self.ax.scatter([self.target_x], [self.target_y], s=220, color="#f85149", marker="*", zorder=5)
        self.ax.text(self.target_x, self.target_y + 0.14, "BEACON", color="#ffa198", fontsize=8, ha="center", fontweight="bold")

        elbow_x = self.l1 * math.cos(self.theta1)
        elbow_y = self.l1 * math.sin(self.theta1)
        ee_x = elbow_x + self.l2 * math.cos(self.theta1 + self.theta2)
        ee_y = elbow_y + self.l2 * math.sin(self.theta1 + self.theta2)

        self.ax.plot([0.0, elbow_x, ee_x], [0.0, elbow_y, ee_y], color="#58a6ff", linewidth=5, solid_capstyle="round", zorder=4)
        self.ax.scatter([0.0, elbow_x], [0.0, elbow_y], s=75, color="#c9d1d9", zorder=5)
        ee_color = "#3fb950" if self.gripper_closed else "#e3b341"
        self.ax.scatter([ee_x], [ee_y], s=115, color=ee_color, marker="D" if self.gripper_closed else "o", zorder=6)
        self.ax.text(ee_x, ee_y - 0.18, "GRIP" if self.gripper_closed else "OPEN", color=ee_color, fontsize=7.5, ha="center", fontweight="bold")

        self.ax.scatter([self.rover_x], [self.rover_y], s=170, color="#d2a8ff", marker="s", zorder=5)
        hx = self.rover_x + 0.28 * math.cos(self.rover_heading)
        hy = self.rover_y + 0.28 * math.sin(self.rover_heading)
        self.ax.plot([self.rover_x, hx], [self.rover_y, hy], color="#f0883e", linewidth=2.5, zorder=6)
        self.ax.text(self.rover_x, self.rover_y - 0.20, "ROVER", color="#d2a8ff", fontsize=7.5, ha="center", fontweight="bold")

        self.ax.set_title(
            f"NODE 3 ROBOTICS (GEN-{generation} | PREC {int(self.precision*100)}% | FIT={fitness:.2f})\n"
            f"Controller: {self.active_skill_name} | Captures: {self.captures}",
            color="#c9d1d9",
            fontsize=9.5,
            fontweight="bold",
        )
        self.ax.set_xlabel(self.last_reflex_msg, color="#7ee787", fontsize=8.5, fontweight="bold")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

