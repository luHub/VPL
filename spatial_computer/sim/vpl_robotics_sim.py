import math
import matplotlib.pyplot as plt
import numpy as np

class VPLRoboticsEmbodiment:
    """Swarm Node 3: Autonomous 2-Link IK Robotic Arm & Rover driven directly by Node 1's VPL Cortex."""
    def __init__(self, code_forge=None):
        self.code_forge = code_forge

        # 2-Link Robotic Arm state (anchored at origin 0, 0; max reach = 2.10)
        self.l1 = 1.15
        self.l2 = 0.95
        self.theta1 = 0.65
        self.theta2 = -0.55
        self.gripper_closed = False

        # Autonomous Rover state (roaming [-2.2, 2.2])
        self.rover_x = -1.2
        self.rover_y = -1.1
        self.rover_heading = 0.4
        self.rover_speed = 0.0

        # Target Beacon state (starts inside Arm reach so Node 1 immediately reaches for it)
        self.target_x = 1.15
        self.target_y = 0.85
        self.captures = 0
        self.active_skill_name = "DIRECT_PHASOR"
        self.last_reflex_msg = "NODE 1 AUTONOMOUS ARM & ROVER ONLINE"
        self._step_counter = 0

        # Dedicated Live 2D Robotics Viewport with Click-to-Place Beacon
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(6.4, 6.2))
        self.fig.patch.set_facecolor("#0d1117")
        if self.fig.canvas.manager:
            self.fig.canvas.manager.set_window_title("VPL Swarm Node 3 — Autonomous 2D Robotic Arm & Rover")
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _on_click(self, event):
        if event.inaxes == self.ax and event.xdata is not None and event.ydata is not None:
            self.target_x = float(np.clip(event.xdata, -2.0, 2.0))
            self.target_y = float(np.clip(event.ydata, -2.0, 2.0))
            self.last_reflex_msg = f"NEW TARGET SET ({self.target_x:.2f}, {self.target_y:.2f})"

    def _apply_ast_skill_filter(self, vec: np.ndarray) -> np.ndarray:
        """Filters Node 1's 8D neural stream through Worker 3's latest verified Python AST skill."""
        if self.code_forge is None or not self.code_forge.verified_skills:
            self.active_skill_name = "DIRECT_PHASOR"
            return vec

        latest_file = self.code_forge.verified_skills[-1]
        topic = latest_file.replace("vpl_skill_", "").replace(".py", "").upper()
        ok, _, out_dict = self.code_forge.invoke_skill(topic, vec)
        if ok and out_dict and "output" in out_dict:
            self.active_skill_name = f"AST:{topic}"
            transformed = np.array(out_dict["output"][:8], dtype=float)
            return 0.55 * vec + 0.45 * np.clip(transformed, -1.5, 1.5)
        return vec

    def _solve_2link_ik(self, tx: float, ty: float) -> tuple[float, float] | None:
        """Analytical 2-DOF Inverse Kinematics solver for target (tx, ty); returns None if out of reach."""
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
        """Drives the 2-link Arm & Rover autonomously from Node 1's 8D neural phasors & proto-words."""
        self._step_counter += 1
        drive_vec = self._apply_ast_skill_filter(0.65 * w1_out + 0.35 * sensor_vec)
        neural_energy = float(np.linalg.norm(drive_vec))

        # 1. Autonomous 2-Link Robotic Arm Control driven by Node 1
        ik_angles = self._solve_2link_ik(self.target_x, self.target_y)
        if ik_angles is not None:
            goal_t1, goal_t2 = ik_angles
            mod_t1 = 0.14 * float(np.tanh(drive_vec[0] - drive_vec[1]))
            mod_t2 = 0.14 * float(np.tanh(drive_vec[2] - drive_vec[3]))
            gain = min(0.24, 0.09 + 0.08 * neural_energy)
            self.theta1 += gain * ((goal_t1 + mod_t1) - self.theta1)
            self.theta2 += gain * ((goal_t2 + mod_t2) - self.theta2)
        else:
            sweep_phase = self._step_counter * 0.055
            scan_t1 = 1.15 * math.sin(sweep_phase) + 0.55 * float(np.tanh(drive_vec[0] - drive_vec[1]))
            scan_t2 = 0.95 * math.cos(sweep_phase * 1.3) + 0.55 * float(np.tanh(drive_vec[2] - drive_vec[3]))
            self.theta1 += 0.10 * (scan_t1 - self.theta1)
            self.theta2 += 0.10 * (scan_t2 - self.theta2)

        # Compute forward kinematics for Arm Elbow & End-Effector
        elbow_x = self.l1 * math.cos(self.theta1)
        elbow_y = self.l1 * math.sin(self.theta1)
        ee_x = elbow_x + self.l2 * math.cos(self.theta1 + self.theta2)
        ee_y = elbow_y + self.l2 * math.sin(self.theta1 + self.theta2)
        ee_dist = math.hypot(self.target_x - ee_x, self.target_y - ee_y)

        # Gripper closes automatically when near beacon OR when Node 1 speaks/infers
        if ee_dist < 0.35 or drive_vec[4] > 0.60 or bool(heard_word):
            self.gripper_closed = True
        elif drive_vec[5] > 0.55 or ee_dist > 0.55:
            self.gripper_closed = False

        # 2. Steer Autonomous Rover toward Target Beacon modulated by Node 1 channels 6 & 7
        dx = self.target_x - self.rover_x
        dy = self.target_y - self.rover_y
        dist_to_target = math.hypot(dx, dy)
        desired_angle = math.atan2(dy, dx)
        angle_diff = (desired_angle - self.rover_heading + math.pi) % (2 * math.pi) - math.pi

        phasor_turn = 0.22 * float(np.tanh(drive_vec[6] - drive_vec[7]))
        self.rover_heading += 0.16 * angle_diff + phasor_turn
        self.rover_speed = min(0.085, 0.020 + 0.028 * neural_energy)

        self.rover_x = float(np.clip(self.rover_x + self.rover_speed * math.cos(self.rover_heading), -2.05, 2.05))
        self.rover_y = float(np.clip(self.rover_y + self.rover_speed * math.sin(self.rover_heading), -2.05, 2.05))

        if heard_word:
            self.last_reflex_msg = f"NODE 1 VOICE '{heard_word}' -> IK ARM/ROVER"
        elif inferred_txt:
            self.last_reflex_msg = f"NODE 1 RULE: {inferred_txt[:34]}"

        # 3. Check Target Capture by either Arm End-Effector or Rover
        tactile_feedback = np.zeros(8)
        reflex_event = None

        if ee_dist < 0.24 or dist_to_target < 0.24:
            actor = "ARM_GRIP" if ee_dist <= dist_to_target else "ROVER"
            self.captures += 1
            rng = np.random.default_rng(self.captures * 7919 + self._step_counter)
            self.target_x = float(rng.uniform(-1.75, 1.75))
            self.target_y = float(rng.uniform(-1.75, 1.75))
            tactile_feedback = np.array([1.1, 0.9, 1.2, 0.8, 1.0, 0.7, 0.9, 1.1])
            reflex_event = f"{actor}_CAPTURED_#{self.captures}"
            self.last_reflex_msg = f"{actor} CAPTURED BEACON #{self.captures}! ({self.active_skill_name})"

        return tactile_feedback, reflex_event

    def render(self, generation: int = 1, fitness: float = 0.0):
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
            f"NODE 3 EMBODIED ROBOTICS (GEN-{generation} | FIT={fitness:.2f})\n"
            f"Controller: {self.active_skill_name} | Captures: {self.captures}",
            color="#c9d1d9",
            fontsize=9.5,
            fontweight="bold",
        )
        self.ax.set_xlabel(self.last_reflex_msg, color="#7ee787", fontsize=8.5, fontweight="bold")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

