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
        if self.code_forge is None:
            return vec
        from .vpl_code_forge import SKILLS_DIR

        if hasattr(self.code_forge, "_load_registry"):
            self.code_forge._load_registry()
        disk_skills = sorted(
            f for f in os.listdir(SKILLS_DIR)
            if f.startswith("vpl_skill_") and f.endswith(".py")
        )
        self.code_forge.verified_skills = disk_skills

        motor_skills = [f for f in disk_skills if not f.startswith("vpl_skill_l2_")]
        if not motor_skills:
            return vec

        scores = getattr(self.code_forge, "skill_scores", {})
        best_file = max(motor_skills, key=lambda fn: scores.get(fn, 0.5))
        skill_topic = best_file.replace("vpl_skill_", "").replace(".py", "").upper()
        self.active_skill_name = skill_topic

        ok, _, res = self.code_forge.invoke_skill(skill_topic, vec)
        if ok and res and "output" in res:
            return np.clip(np.array(res["output"][:8], dtype=float), -1.5, 1.5)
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

        # Current end-effector position
        elbow_x = self.l1 * math.cos(self.theta1)
        elbow_y = self.l1 * math.sin(self.theta1)
        ee_x = elbow_x + self.l2 * math.cos(self.theta1 + self.theta2)
        ee_y = elbow_y + self.l2 * math.sin(self.theta1 + self.theta2)

        # Rich 8D spatial-kinematic feature vector (includes cross-terms for nonlinear 2-link reach)
        err_x = (self.target_x - ee_x) / 2.0
        err_y = (self.target_y - ee_y) / 2.0
        rov_dx = (self.target_x - self.rover_x) / 2.0
        rov_dy = (self.target_y - self.rover_y) / 2.0
        embodied_state = np.array([
            math.tanh(err_x) * (0.75 + 0.25 * drive_vec[0]),
            math.tanh(err_y) * (0.75 + 0.25 * drive_vec[1]),
            math.tanh(err_x) * math.cos(self.theta1) + math.tanh(err_y) * math.sin(self.theta1),
            -math.tanh(err_x) * math.sin(self.theta1 + self.theta2) + math.tanh(err_y) * math.cos(self.theta1 + self.theta2),
            math.tanh(rov_dx) * math.cos(self.rover_heading) + math.tanh(rov_dy) * math.sin(self.rover_heading),
            -math.tanh(rov_dx) * math.sin(self.rover_heading) + math.tanh(rov_dy) * math.cos(self.rover_heading),
            float(np.tanh(drive_vec[2] - drive_vec[3])),
            1.0,  # bias feature
        ], dtype=float)

        if self.motor_W.shape[0] < 4:
            padded = np.random.normal(0.0, 0.15, (4, 8))
            padded[: self.motor_W.shape[0], : min(8, self.motor_W.shape[1])] = self.motor_W[:, :8]
            self.motor_W = padded

        if not hasattr(self, "_e_trace"):
            self._e_trace = np.zeros((4, 8), dtype=float)
            self._r_baseline = 0.0

        # Policy forward pass + structured Gaussian exploration perturbation
        mu = np.tanh(self.motor_W[:4, :8] @ embodied_state)
        explore_sigma = max(0.06, 0.55 * (1.0 - 0.85 * self.precision))
        rng_exp = np.random.default_rng(self._step_counter * 137 + self.captures)
        explore_noise = rng_exp.normal(0.0, explore_sigma, 4)
        action = np.clip(mu + explore_noise, -1.0, 1.0)

        # Apply learned neural torques to 2-Link Arm
        self.theta1 += 0.18 * float(action[0])
        self.theta2 += 0.22 * float(action[1])
        self.theta2 = float(np.clip(self.theta2, -2.65, 2.65))

        new_elbow_x = self.l1 * math.cos(self.theta1)
        new_elbow_y = self.l1 * math.sin(self.theta1)
        new_ee_x = new_elbow_x + self.l2 * math.cos(self.theta1 + self.theta2)
        new_ee_y = new_elbow_y + self.l2 * math.sin(self.theta1 + self.theta2)
        ee_dist = math.hypot(self.target_x - new_ee_x, self.target_y - new_ee_y)

        # Apply learned neural drive to Rover Base
        self.rover_heading += 0.20 * float(action[2])
        self.rover_speed = max(0.0, 0.065 * (0.5 + 0.5 * float(action[3])))
        self.rover_x = float(np.clip(self.rover_x + self.rover_speed * math.cos(self.rover_heading), -2.05, 2.05))
        self.rover_y = float(np.clip(self.rover_y + self.rover_speed * math.sin(self.rover_heading), -2.05, 2.05))
        dist_to_target = math.hypot(self.target_x - self.rover_x, self.target_y - self.rover_y)

        # REINFORCE Perturbation Policy Gradient + Eligibility Trace
        combined_dist = 0.72 * ee_dist + 0.28 * dist_to_target
        progress = self._prev_ee_dist - combined_dist
        self._prev_ee_dist = combined_dist

        # Update eligibility trace with actual exploration perturbation
        self._e_trace = 0.75 * self._e_trace + np.outer(explore_noise, embodied_state)
        reward = float(np.clip(progress * 10.0, -1.5, 1.5))
        advantage = reward - self._r_baseline
        self._r_baseline = 0.92 * self._r_baseline + 0.08 * reward

        self.motor_W[:4, :8] = np.clip(
            0.998 * self.motor_W[:4, :8] + 0.085 * advantage * self._e_trace,
            -2.2,
            2.2,
        )
        if reward > 0.08:
            self.precision = min(0.98, self.precision + 0.0025)

        if ee_dist < 0.35 or drive_vec[4] > 0.60 or bool(heard_word):
            self.gripper_closed = True
        elif drive_vec[5] > 0.55 or ee_dist > 0.55:
            self.gripper_closed = False

        if heard_word:
            self.last_reflex_msg = f"VOICE '{heard_word}' -> RL ARM ({int(self.precision*100)}%)"
        elif inferred_txt:
            self.last_reflex_msg = f"RULE: {inferred_txt[:26]} ({int(self.precision*100)}%)"

        # Check Target Capture -> Strong Policy Reinforcement & Spawn Reachable Target
        tactile_feedback = np.zeros(8)
        reflex_event = None

        if ee_dist < 0.26 or dist_to_target < 0.26:
            actor = "RL_ARM" if ee_dist <= dist_to_target else "RL_ROVER"
            self.captures += 1
            self.precision = min(0.98, self.precision + 0.06)
            self.motor_W[:4, :8] = np.clip(
                self.motor_W[:4, :8] + 0.22 * self._e_trace,
                -2.2,
                2.2,
            )
            self._e_trace *= 0.0
            if self._current_skill_file:
                prev_s = self.skill_scores.get(self._current_skill_file, 0.5)
                self.skill_scores[self._current_skill_file] = min(2.0, prev_s + 0.15)
            self._save_motor_memory()

            # Spawn next beacon strictly inside the 2-link arm physical reach envelope
            rng = np.random.default_rng(self.captures * 7919 + self._step_counter)
            max_r = max(0.6, (self.l1 + self.l2) * 0.88)
            min_r = max(0.25, abs(self.l1 - self.l2) + 0.12)
            r_spawn = float(rng.uniform(min_r, max_r))
            ang_spawn = float(rng.uniform(-math.pi, math.pi))
            self.target_x = float(r_spawn * math.cos(ang_spawn))
            self.target_y = float(r_spawn * math.sin(ang_spawn))
            self._prev_ee_dist = 0.72 * math.hypot(self.target_x - new_ee_x, self.target_y - new_ee_y) + 0.28 * math.hypot(self.target_x - self.rover_x, self.target_y - self.rover_y)
            tactile_feedback = np.array([1.1, 0.9, 1.2, 0.8, 1.0, 0.7, 0.9, 1.1])
            reflex_event = f"{actor}_CAPTURED_#{self.captures}"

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

