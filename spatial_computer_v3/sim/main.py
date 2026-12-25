from spatial_computer_v3.sim.vpl_basis_discovery import RecursiveBasisEngine
import json
import argparse
import os
import time
import numpy as np
from .hub_router import HubStarRouter
from .vision_io import CameraVisionIO
from .voice_synth import synthesize_word, synthesize_state_lexicom
from .flash_storage import QSPIFlashStorage
from .dream_engine import DreamConsolidator
from .vpl_swarm import VPLSwarmLink
from .vpl_writer import VPLSymbolicWriter
from .vpl_text_io import VPLTextReader
from .vpl_mitosis import VPLMitosisEngine
from .vpl_desktop_reader import VPLDesktopWebReader
from .vpl_binder import VPLConceptBinder
from .vpl_rule_feedback import VPLRuleFeedbackEngine
from .vpl_code_forge import Worker3CodeForge
from .vpl_robotics_sim import VPLRoboticsEmbodiment
from .vpl_layer2 import VPLLayer2Reasoner, speak_system2_english
from spatial_computer_v2.night_witch.hook import trigger_background_audit

try:
    import sounddevice as sd
    HAS_AUDIO = True
except (ImportError, OSError):
    HAS_AUDIO = False

NAMED_LEXICOMS = {
}

class AudioReflexIO:
    """Stereo VPL Formant Lexicom Synthesizer with Emergent Proto-Word Concept Binding."""
    def __init__(self, use_mic: bool = True, node_id: int = 1):
        self.node_id = node_id
        self.latest_bands = np.zeros(8)
        self.noise_floor = np.full(8, 0.08, dtype=float)
        self.calib_blocks = 40
        self.stream = None
        self.scale_hz = np.array([261.6, 311.1, 349.2, 392.0, 466.2, 523.3, 622.3, 784.0])
        self.last_coined_word: str = ""
        if use_mic and HAS_AUDIO:
            try:
                self.stream = sd.InputStream(
                    channels=1, samplerate=16000, blocksize=256, callback=self._cb
                )
                self.stream.start()
            except Exception:
                self.stream = None

    def recalibrate(self):
        self.noise_floor = np.full(8, 0.05, dtype=float)
        self.calib_blocks = 40

    def _cb(self, indata, frames, time_info, status):
        fft_mag = np.abs(np.fft.rfft(indata[:, 0]))[:32]
        raw_bands = fft_mag.reshape(8, 4).mean(axis=1)

        if self.calib_blocks > 0:
            self.noise_floor = np.maximum(self.noise_floor, raw_bands * 1.35 + 0.02)
            self.calib_blocks -= 1
            self.latest_bands = np.zeros(8)
            return

        clean_bands = np.maximum(0.0, raw_bands - self.noise_floor) * 3.0
        self.latest_bands = np.clip(clean_bands, 0.0, 1.5)

    def speak_word(self, word_key: str, mastery: float = 1.0, surprise: float = 0.0):
        """Plays a named 3-formant stereo VPL vocal lexicom."""
        if not HAS_AUDIO:
            return
        wave = synthesize_word(
            word_key,
            mastery=mastery,
            sr=16000,
            node_id=self.node_id,
            surprise=surprise,
        )
        try:
            sd.play(wave, samplerate=16000, blocking=False)
        except Exception:
            pass

    def speak_state_lexicom(
        self,
        state_vec: np.ndarray,
        mastery: float = 1.0,
        surprise: float = 0.0,
        chain_depth: int = 1,
        concept_label: str = "",
        binder=None,
        text_reader=None,
    ) -> str:
        """Speaks an emergent CV proto-word and binds it back to its concept in binder & rule_graph."""
        wave, spoken_word = synthesize_state_lexicom(
            state_vec,
            mastery=mastery,
            sr=16000,
            node_id=self.node_id,
            surprise=surprise,
            chain_depth=chain_depth,
            return_word=True,
        )
        self.last_coined_word = spoken_word

        if HAS_AUDIO:
            try:
                sd.play(wave, samplerate=16000, blocking=False)
            except Exception:
                pass

        clean_concept = concept_label.strip().upper()
        if clean_concept and binder is not None and spoken_word != "SIL":
            binder.bind(spoken_word, state_vec)
            binder.set_video_caption(f"VOICE '{spoken_word}' -> {clean_concept[:22]}", ttl=55)

        if clean_concept and text_reader is not None and spoken_word not in (clean_concept, "SIL"):
            with text_reader.lock:
                if spoken_word not in text_reader.rule_graph:
                    if len(text_reader.rule_graph) < 16384:
                        text_reader.rule_graph[spoken_word] = clean_concept
                    print(f"[VPL NODE {self.node_id} LEXICON] Coined '{spoken_word}' -> {clean_concept}")

        return spoken_word

    def speak_phasor_chord(self, sensor_vec: np.ndarray, mode: str = "SYNTH", duration: float = 0.12):
        if not HAS_AUDIO:
            return
        dom_idx = int(np.argmax(sensor_vec))
        base_f = self.scale_hz[dom_idx]
        t = np.linspace(0, duration, int(16000 * duration), endpoint=False)
        env = np.sin(np.pi * t / duration)
        mono = 0.12 * (
            np.sin(2 * np.pi * base_f * t)
            + 0.35 * np.sin(2 * np.pi * (base_f * 2.0) * t)
        ) * env
        gain_l, gain_r = (0.85, 0.40) if self.node_id == 1 else (0.40, 0.85)
        stereo = np.stack([gain_l * mono, gain_r * mono], axis=-1).astype(np.float32)
        try:
            sd.play(stereo, samplerate=16000, blocking=False)
        except Exception:
            pass

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass

def main():
    basis_engine = RecursiveBasisEngine(ambient_dim=16, max_dims=16)
    parser = argparse.ArgumentParser(description="VPL Spatial Computer Simulator v2")
    parser.add_argument("--node", type=int, default=1, choices=[1, 2, 3], help="Swarm Node ID (1, 2, or 3)")
    parser.add_argument("--gen", type=int, default=1, help="Evolutionary Generation number")
    parser.add_argument("--child", action="store_true", help="Spawned Swarm child (skips hardware camera)")
    parser.add_argument("--headless", action="store_true", help="Run without GUI/camera windows")
    parser.add_argument("--inject-hello", action="store_true", help="Inject synthetic 'Hello' burst")
    parser.add_argument("--quantize", choices=["float", "q8.8"], default="float")
    args = parser.parse_args()

    hub = HubStarRouter(q88=(args.quantize == "q8.8"))
    swarm = VPLSwarmLink(node_id=args.node)
    flash_file = os.path.join(os.path.dirname(__file__), f"vpl_qspi_flash_node{swarm.node_id}.npz")
    flash = QSPIFlashStorage(filepath=flash_file)
    dreamer = DreamConsolidator(idle_threshold_ticks=140)
    writer = VPLSymbolicWriter(node_id=swarm.node_id)
    text_reader = VPLTextReader(node_id=swarm.node_id)
    desktop_reader = VPLDesktopWebReader(text_reader, watch_clipboard=(swarm.node_id == 1 and not args.child))
    binder = VPLConceptBinder()
    rule_feedback = VPLRuleFeedbackEngine(cooldown_sec=3.0)
    code_forge = Worker3CodeForge(node_id=swarm.node_id)
    mitosis = VPLMitosisEngine(generation=args.gen)
    vocal_mastery, saved_gen = flash.load_checkpoint(hub, text_reader=text_reader)
    mitosis.generation = max(args.gen, saved_gen)

    # Initialize System 2 Deliberative Reasoning & Online English Generator, coupled to Hub
    corpus_file = os.path.join(os.path.dirname(__file__), "vpl_layer2_corpus.json")
    layer2 = VPLLayer2Reasoner(surprise_threshold=0.85, max_beam_depth=8, corpus_path=corpus_file)
    l2_nodes = layer2.sync_from_text_reader(text_reader)
    hub.attach_layer2(layer2)
    layer2.attach_code_forge(code_forge)

    print(
        f"[VPL NODE {swarm.node_id} | GEN-{mitosis.generation} | L2-NODES={l2_nodes} | VOCAB={layer2.vocab_count}] "
        "Commands: 'ASK <QUESTION>', 'THINK <TOPIC>', 'CODE <TOPIC>', 'RUN <TOPIC>', 'BIND <WORD>', 'A -> B', 'DEEP <url>', 'RULES', 'MITOSIS'"
    )

    use_hw_sensors = (not args.headless) and (not args.child) and (swarm.node_id == 1)
    audio = AudioReflexIO(use_mic=use_hw_sensors, node_id=swarm.node_id)
    cam = CameraVisionIO() if use_hw_sensors else None
    robot_body = VPLRoboticsEmbodiment(code_forge=code_forge) if (swarm.node_id == 3 and not args.headless) else None
    hud = (
        None
        if args.headless
        else __import__("spatial_computer_v2.sim.hud_display", fromlist=["ZeroLagHDMIHUD"]).ZeroLagHDMIHUD()
    )
    if hud and hud.fig.canvas.manager:
        hud.fig.canvas.manager.set_window_title(f"VPL Spatial Computer v2 — Node {swarm.node_id} (GEN-{mitosis.generation})")

    hello_countdown = 12 if args.inject_hello else 0
    last_chime_tick = -300
    last_gesture_infer_tick = -300
    muted = False
    was_reprogramming = False
    was_dreaming = False
    status = None
    latest_hw_vec = np.zeros(8)
    steps = 120 if args.headless else 10**9

    try:
        for frame in range(steps):
            reinforce = False
            grew_now = False
            mitosis_now = False
            code_event_glyph = None
            newly_learned_rule = None
            chain_depth = 1

            if hud:
                key = hud.pop_key()
                if key in ("q", "escape"):
                    break
                elif key == "m":
                    muted = not muted
                    hub.last_event = f"AUDIO REFLEX {'MUTED' if muted else 'ACTIVE'}"
                elif key == "c":
                    audio.recalibrate()
                    if cam:
                        cam.calib_frames = 30
                    hub.last_event = "RECALIBRATING AMBIENT NOISE FLOOR..."
                elif key == "x":
                    vocal_mastery, mitosis.generation = flash.erase_flash(hub, text_reader=text_reader)
                elif key == "d":
                    dreamer.quiet_ticks = dreamer.idle_threshold_ticks
                    dreamer.is_dreaming = True
                    layer2.rem_sleep_distill(text_reader=text_reader, save_dir=os.path.dirname(__file__))
                    hub.sync_layer2_q8_policy()
                    hub.last_event = layer2.latest_thought[:66]
                    print(layer2.latest_thought)
                elif key == "g":
                    target_child = 2 if swarm.node_id == 1 else 1
                    next_g = mitosis.spawn_mutated_child(hub, vocal_mastery, text_reader=text_reader, target_node=target_child)
                    mitosis.generation = max(mitosis.generation, next_g)
                    mitosis_now = True
                elif key == "n":
                    if hub.worker1.grow_neurons(count=4000):
                        grew_now = True
                        hub.last_neurogenesis_tick = hub.clock.tick_count
                        hub.last_event = f"NEUROGENESIS: GREW TO {hub.worker1.active_neurons}/80000N"
                    else:
                        hub.last_event = "CORTEX AT MAX CAPACITY (80000/80000N)"
                elif key == "h":
                    hello_countdown = 12
                elif key == " ":
                    reinforce = True
                    vocal_mastery = min(1.0, vocal_mastery + 0.34)
                elif key == "1":
                    hub.request_worker3_swap("VOICE_FORMANT")
                elif key == "2":
                    hub.request_worker3_swap("ADAPTIVE_DENOISE")
                elif key == "3":
                    hub.request_worker3_swap("PHASOR_SYNTH")
                elif key == "4":
                    hub.request_worker3_swap("CODE_FORGE")
                    probe_vec = status["w1_out"] if status is not None else np.ones(8)
                    ok, msg, code_rule = code_forge.synthesize_execute_and_learn("HARMONIC_PROBE", probe_vec, text_reader=text_reader)
                    hub.last_event = msg
                    newly_learned_rule = code_rule
                    code_event_glyph = ("CODE_OK", "#3fb950") if ok else ("CODE_DROP", "#f85149")
                    print(f"[WORKER 3 CODE FORGE] {msg}")
                    if not ok:
                        print(layer2.counterfactual_code_critic("HARMONIC_PROBE", msg, text_reader=text_reader))
                elif key == "a":
                    hub.auto_adapt = not hub.auto_adapt

            # 1. Local sensory intake (Mic + Vision + Live Text/Clipboard/Web Reader)
            is_self_speaking = (hub.clock.tick_count - last_chime_tick) < 180
            if hello_countdown > 0:
                audio_vec = np.array([0.9, 1.1, 0.7, 0.4, 0.8, 0.3, 0.2, 0.5]) + np.random.normal(0, 0.15, 8)
                hello_countdown -= 1
            elif audio.stream is not None and not is_self_speaking:
                audio_vec = audio.latest_bands
            else:
                audio_vec = np.zeros(8)

            vis_bands, cam_frame = cam.read_visual_bands() if cam else (np.zeros(8), None)
            latest_hw_vec = np.maximum(audio_vec, vis_bands)

            text_vec, raw_read, inferred_txt = text_reader.step_text_intake()
            web_or_file_event = None
            ran_skill_vec = None
            active_concept_hint = ""

            if raw_read:
                cur_s_gain = 1.0 + (float(status["surprise"]) if status is not None else 0.0)
                layer2.ingest_sentence(raw_read, surprise_gain=cur_s_gain, save=False)

                upper_read = raw_read.strip().upper()
                active_concept_hint = upper_read.split("->")[-1].strip()[:24]
                if upper_read in ("SAVE", "SAVE RULES"):
                    flash.save_checkpoint(hub, vocal_mastery, text_reader=text_reader, generation=mitosis.generation)
                    layer2._save_language_memory()
                    trigger_background_audit(quantize_q8_8=True, rollback_on_reject=False, auto_prune=False)
                    hub.last_event = f"SAVED GEN-{mitosis.generation}, {len(text_reader.rule_graph)} RULES & {layer2.vocab_count} WORDS"
                    binder.set_video_caption(hub.last_event, ttl=45)
                    print(f"[VPL NODE {swarm.node_id}] Saved GEN-{mitosis.generation}, {len(text_reader.rule_graph)} rules & {layer2.vocab_count} English words.")
                elif upper_read.startswith("SUMMARIZE "):
                    target_file = raw_read.strip()[10:].strip().strip("\"'")
                    ans = layer2.summarize_file(target_file, num_sentences=3, text_reader=text_reader)
                    hub.last_event = ans[:66]
                    binder.set_video_caption(ans[:42], ttl=80)
                    ran_skill_vec = text_reader.encode_text_to_vector(ans)
                    reinforce = True
                    code_event_glyph = ("L2_SUM", "#3fb950")
                    print(f"\n{ans}")
                    if not muted:
                        speak_system2_english(ans)
                elif upper_read.startswith("SAVE "):
                    cart_name = "".join(c for c in raw_read.strip()[5:].strip().lower() if c.isalnum() or c in ("_", "-"))
                    if cart_name:
                        import shutil
                        sim_dir = os.path.dirname(__file__)
                        cart_dir = os.path.join(sim_dir, "cartridges", cart_name)
                        os.makedirs(cart_dir, exist_ok=True)
                        layer2.sync_from_text_reader(text_reader)
                        layer2._save_language_memory()
                        with text_reader.lock:
                            rules_snap = dict(text_reader.rule_graph)
                        with open(os.path.join(sim_dir, "vpl_swarm_rules.json"), "w") as f_out:
                            json.dump(rules_snap, f_out, indent=2)
                        for fn in ("vpl_layer2_corpus.json", "vpl_swarm_rules.json", "vpl_layer2_q8_policy.json"):
                            src_f = os.path.join(sim_dir, fn)
                            if os.path.exists(src_f):
                                shutil.copy2(src_f, os.path.join(cart_dir, fn))
                        msg = f"[CARTRIDGE SAVED: {cart_name.upper()} | VOCAB={layer2.vocab_count}W | NODES={len(layer2.graph)}]"
                        hub.last_event = msg[:66]
                        binder.set_video_caption(f"SAVED: {cart_name.upper()}", ttl=90)
                        code_event_glyph = ("MIND_SAVE", "#38bdf8")
                        print(f"\n{msg}")
                    else:
                        print("\n[SAVE ERROR] Provide a valid cartridge name (e.g., SAVE my_mind)")
                elif upper_read.startswith("LOAD "):
                    cart_name = raw_read.strip()[5:].strip().lower()
                    cart_dir = os.path.join(os.path.dirname(__file__), "cartridges", cart_name)
                    if os.path.isdir(cart_dir):
                        import shutil
                        for fn in ("vpl_layer2_corpus.json", "vpl_swarm_rules.json", "vpl_layer2_q8_policy.json"):
                            src_f = os.path.join(cart_dir, fn)
                            if os.path.exists(src_f):
                                shutil.copy2(src_f, os.path.join(os.path.dirname(__file__), fn))
                        layer2.__init__(corpus_path=os.path.join(os.path.dirname(__file__), "vpl_layer2_corpus.json"))
                        with text_reader.lock:
                            text_reader.rule_graph.clear()
                            try:
                                if os.path.exists(os.path.join(cart_dir, "vpl_swarm_rules.json")):
                                    text_reader.rule_graph.update(json.load(open(os.path.join(cart_dir, "vpl_swarm_rules.json"))))
                            except Exception:
                                pass
                        layer2.sync_from_text_reader(text_reader)
                        msg = f"[CARTRIDGE LOADED: {cart_name.upper()} | VOCAB={layer2.vocab_count}W | NODES={len(layer2.graph)}]"
                        hub.last_event = msg[:66]
                        binder.set_video_caption(f"BRAIN: {cart_name.upper()}", ttl=90)
                        code_event_glyph = ("MIND_SWAP", "#c084fc")
                        print(f"\n{msg}")
                    else:
                        avail = os.listdir(os.path.join(os.path.dirname(__file__), "cartridges"))
                        print(f"\n[CARTRIDGE NOT FOUND] Available: {avail}")
                    _vec16 = np.tile(text_reader.encode_text_to_vector(raw_read), 2)[:16]
                    _disc = basis_engine.observe_and_discover(_vec16, surprise=1.65, label_hint=[w.strip("?.!,") for w in raw_read.split() if w.upper() not in {"ASK","LOAD","SAVE","THINK","WHAT","IS","A","AN","THE"}][-1] if [w for w in raw_read.split() if w.upper() not in {"ASK","LOAD","SAVE","THINK","WHAT","IS","A","AN","THE"}] else "STIM")
                    if _disc is not None:
                        print(f"[VPL BASIS DISCOVERY] Minted orthogonal axis v{_disc['dim_index']} ({_disc['label']}) | ||e_perp||={_disc['residual_norm']} | Space=R^{_disc['total_dims']}")
                elif upper_read == "BASIS":
                    print(f"\n{basis_engine.summary()}")
                elif upper_read.startswith("ASK "):
                    question_txt = raw_read.strip()[4:].strip()
                    layer2.sync_from_text_reader(text_reader)
                    ans = layer2.answer_question(question_txt, text_reader=text_reader)
                    hub.last_event = ans[:66]
                    binder.set_video_caption(ans[:42], ttl=75)
                    # Feed System 2 answer back into Layer 1 cortex & Calligraphic Scroll
                    ran_skill_vec = text_reader.encode_text_to_vector(ans)
                    reinforce = True
                    code_event_glyph = ("L2_ANS", "#fbbf24")
                    print(f"\n{ans}")
                    if not muted:
                        speak_system2_english(ans)
                elif upper_read.startswith("THINK "):
                    q_topic = upper_read[6:].strip()
                    layer2.sync_from_text_reader(text_reader)
                    chain = layer2.tree_of_thought_search(q_topic, depth=8)
                    thought = layer2.verbalize_chain(
                        chain,
                        audio.last_coined_word,
                        float(status["surprise"]) if status is not None else 1.0,
                    )
                    layer2.latest_thought = thought
                    hub.last_event = thought[:66]
                    binder.set_video_caption(thought[:42], ttl=70)
                    print(f"\n{thought}")
                    if not muted:
                        speak_system2_english(thought)
                elif upper_read.startswith("CODE "):
                    topic_name = upper_read[5:].strip()
                    hub.request_worker3_swap("CODE_FORGE")
                    seed_vec = latest_hw_vec if float(np.linalg.norm(latest_hw_vec)) > 0.1 else (status["w1_out"] if status is not None else np.ones(8))
                    ok, msg, code_rule = code_forge.synthesize_execute_and_learn(topic_name, seed_vec, text_reader=text_reader)
                    hub.last_event = msg
                    binder.set_video_caption(msg, ttl=60)
                    newly_learned_rule = code_rule
                    code_event_glyph = ("CODE_OK", "#3fb950") if ok else ("CODE_DROP", "#f85149")
                    print(f"[WORKER 3 CODE FORGE] {msg}")
                    if not ok:
                        print(layer2.counterfactual_code_critic(topic_name, msg, text_reader=text_reader))
                elif upper_read.startswith("RUN "):
                    topic_name = upper_read[4:].strip()
                    seed_vec = latest_hw_vec if float(np.linalg.norm(latest_hw_vec)) > 0.1 else (status["w1_out"] if status is not None else np.ones(8))
                    ok, msg, res_dict = code_forge.invoke_skill(topic_name, seed_vec)
                    hub.last_event = msg
                    binder.set_video_caption(msg, ttl=55)
                    if ok and res_dict and "output" in res_dict:
                        ran_skill_vec = np.clip(np.array(res_dict["output"][:8], dtype=float), 0.0, 1.5)
                        code_event_glyph = ("CODE_RUN", "#79c0ff")
                    print(f"[WORKER 3 RUN] {msg}")
                elif upper_read.startswith("BIND "):
                    bind_word = upper_read[5:].strip()
                    target_vec = latest_hw_vec if float(np.linalg.norm(latest_hw_vec)) > 0.20 else text_reader.encode_text_to_vector(bind_word)
                    binder.bind(bind_word, target_vec)
                    hub.last_event = f"BOUND AUDIO/VIDEO -> '{bind_word}'"
                    reinforce = True
                else:
                    cmd_status = desktop_reader.handle_command(raw_read)
                    if cmd_status:
                        hub.last_event = cmd_status
                        web_or_file_event = cmd_status
                        binder.set_video_caption(cmd_status, ttl=50)
                        print(f"[VPL NODE {swarm.node_id} FORAGER] {cmd_status}")
                    elif upper_read in ("MITOSIS", "EVOLVE", "SPAWN"):
                        target_child = 2 if swarm.node_id == 1 else 1
                        next_g = mitosis.spawn_mutated_child(hub, vocal_mastery, text_reader=text_reader, target_node=target_child)
                        mitosis.generation = max(mitosis.generation, next_g)
                        mitosis_now = True
                    elif not inferred_txt:
                        hub.last_event = f"READ TEXT: '{upper_read[:38]}'"
                        binder.set_video_caption(f"READ: {upper_read[:34]}", ttl=40)

            # Cross-Modal Video/Audio -> Text Inference
            matched_word = binder.match_sensor_to_word(latest_hw_vec)
            if matched_word and (hub.clock.tick_count - last_gesture_infer_tick > 160):
                last_gesture_infer_tick = hub.clock.tick_count
                chain = text_reader.infer_chain(matched_word)
                inferred_txt = chain if chain else f"GESTURE -> {matched_word}"
                binder.set_video_caption(inferred_txt, ttl=55)

            local_vec = np.maximum(latest_hw_vec, text_vec)
            if ran_skill_vec is not None:
                local_vec = np.maximum(local_vec, ran_skill_vec)

            is_l2_query = bool(raw_read and raw_read.strip().upper().startswith(("ASK ", "THINK ")))
            if (raw_read and any(k in raw_read.upper() for k in ("ASK ", "THINK "))) or (inferred_txt and any(k in inferred_txt.upper() for k in ("ASK ", "THINK "))):
                inferred_txt = None
                with text_reader.lock:
                    for bad_k in [k for k in text_reader.rule_graph if "ASK " in k.upper() or "THINK " in k.upper()]:
                        del text_reader.rule_graph[bad_k]
            if inferred_txt and not web_or_file_event and not code_event_glyph and not is_l2_query:
                clean_streamed = inferred_txt.split("=>")[0].strip()
                if len(clean_streamed.split()) >= 3:
                    layer2.ingest_sentence(clean_streamed, surprise_gain=1.35, save=False)
                local_vec, chain_depth = rule_feedback.compose_rich_vector(inferred_txt, text_reader, local_vec)
                next_hop = rule_feedback.feedback_conclusion(inferred_txt, text_reader)
                display_thought = f"{inferred_txt} (+{next_hop})" if next_hop else inferred_txt
                hub.last_event = f"INFERRED[D{chain_depth}]: {display_thought}"
                binder.set_video_caption(display_thought, ttl=60)
                active_concept_hint = inferred_txt.replace("->", "=>").split("=>")[-1].strip()[:24]
                reinforce = True
                if inferred_txt.startswith("LEARNED RULE: "):
                    newly_learned_rule = inferred_txt.replace("LEARNED RULE: ", "", 1)
                    if "->" in newly_learned_rule:
                        parts = [p.strip() for p in newly_learned_rule.split("->")]
                        for a, b in zip(parts, parts[1:]):
                            layer2.ingest_rule(a, b, weight=1.5)

            # 2. Poll Swarm Peer
            peer_vec, absorbed_mem, synced_rule, promoted_genome = swarm.poll_peer(
                hub, text_reader=text_reader, mitosis=mitosis
            )
            sensor_vec = np.maximum(local_vec, peer_vec)

            # 3. Check idle state for Autonomous REM Dreaming
            raw_energy = float(np.linalg.norm(sensor_vec))
            dreamer.update_idle_state(
                status["surprise"] if status is not None else 0.0,
                raw_energy,
                len(hub.memory.keys) > 0,
            )

            # 4. Execute 16 internal phasor ticks per frame (Hub checks Layer 2 on x0)
            taught_now = reinforce
            save_needed = reinforce or absorbed_mem or promoted_genome or (synced_rule is not None) or (newly_learned_rule is not None)
            dream_compressed = False
            display_vec = sensor_vec
            for _ in range(16):
                if dreamer.is_dreaming:
                    dream_vec, did_compress = dreamer.dream_step(hub)
                    display_vec = dream_vec
                    status = hub.step_tick(dream_vec, reinforce=(hub.clock.tick_count % 16 == 0))
                    if did_compress:
                        save_needed = True
                        dream_compressed = True
                else:
                    status = hub.step_tick(sensor_vec, reinforce=reinforce)
                reinforce = False

            current_fitness = mitosis.update_fitness(hub, status, text_reader=text_reader)

            # Autonomous Post-REM Mitosis & System 2 Policy Distillation Check
            just_finished_dream = was_dreaming and (not dreamer.is_dreaming)
            was_dreaming = dreamer.is_dreaming
            if just_finished_dream:
                layer2.rem_sleep_distill(text_reader=text_reader, save_dir=os.path.dirname(__file__))
                hub.sync_layer2_q8_policy()

            # Upward Asynchronous Bridge: Kalman Surprise Interrupt -> System 2 Deliberation
            if status is not None and not dreamer.is_dreaming:
                seed_concept = active_concept_hint or (matched_word if matched_word else "")
                if seed_concept and status["surprise"] > layer2.surprise_threshold:
                    layer2.on_kalman_interrupt(
                        surprise_et=float(status["surprise"]),
                        seed_concept=seed_concept,
                        proto_word=audio.last_coined_word,
                        enable_tts=(not muted),
                    )

            if not mitosis_now and mitosis.should_auto_mitosis(
                hub, text_reader, swarm.peer_online, just_finished_dream
            ):
                target_child = 2 if swarm.node_id == 1 else 1
                next_g = mitosis.spawn_mutated_child(hub, vocal_mastery, text_reader=text_reader, target_node=target_child)
                mitosis.generation = max(mitosis.generation, next_g)
                mitosis_now = True

            # Autonomous Idle Rule-to-AST Trial-and-Error Experimentation (~every 35s when awake)
            if not code_event_glyph and (hub.clock.tick_count % 560 == 280) and not dreamer.is_dreaming:
                exp_res = code_forge.run_autonomous_experiment(sensor_vec, text_reader=text_reader)
                if exp_res is not None:
                    ok, msg, code_rule = exp_res
                    hub.last_event = msg
                    binder.set_video_caption(msg, ttl=55)
                    newly_learned_rule = code_rule
                    code_event_glyph = ("CODE_OK", "#3fb950") if ok else ("CODE_DROP", "#f85149")
                    save_needed = True
                    print(f"[WORKER 3 AUTO-EXP] {msg}")
                    if not ok:
                        print(layer2.counterfactual_code_critic("AUTO_EXP", msg, text_reader=text_reader))

            # 5. Lexicom Speech & Emergent Proto-Word Concept Binding
            spoken_this_frame = None
            reply_word = swarm.step_reply_timer()
            cur_surprise = float(status["surprise"]) if status is not None else 0.0

            if code_event_glyph and not muted:
                word_code = "NEW_MODE" if code_event_glyph[0] in ("CODE_OK", "CODE_RUN") else "OH_WHAT"
                audio.speak_word(word_code, mastery=max(0.75, vocal_mastery), surprise=cur_surprise)
                spoken_this_frame = code_event_glyph[0]
                last_chime_tick = hub.clock.tick_count

            elif (mitosis_now or promoted_genome) and not muted:
                audio.speak_word("NEW_MODE", mastery=max(0.75, vocal_mastery), surprise=cur_surprise)
                spoken_this_frame = "NEW_MODE"
                last_chime_tick = hub.clock.tick_count

            elif inferred_txt and not web_or_file_event and not muted:
                rich_mastery = min(1.0, max(0.75, vocal_mastery) + 0.06 * (chain_depth - 1))
                coined = audio.speak_state_lexicom(
                    sensor_vec,
                    mastery=rich_mastery,
                    surprise=cur_surprise,
                    chain_depth=chain_depth,
                    concept_label=active_concept_hint,
                    binder=binder,
                    text_reader=text_reader,
                )
                spoken_this_frame = coined
                save_needed = True
                last_chime_tick = hub.clock.tick_count
                print(f"[VPL NODE {swarm.node_id} INFERENCE D{chain_depth}] '{coined}' => {inferred_txt}")

            elif taught_now and not muted:
                teach_vec = sensor_vec if float(np.linalg.norm(sensor_vec)) >= 0.15 else status["w1_out"]
                if float(np.linalg.norm(teach_vec)) < 0.15:
                    teach_vec = np.abs(np.sin(np.arange(8) + hub.clock.tick_count * 0.1)) * 0.45
                coined = audio.speak_state_lexicom(
                    teach_vec,
                    mastery=max(0.65, vocal_mastery),
                    surprise=cur_surprise,
                    concept_label=active_concept_hint or (matched_word if matched_word else "GROUNDED_STATE"),
                    binder=binder,
                    text_reader=text_reader,
                )
                spoken_this_frame = coined
                save_needed = True
                last_chime_tick = hub.clock.tick_count

            elif reply_word and not muted and not dreamer.is_dreaming:
                audio.speak_word(reply_word, mastery=max(0.65, vocal_mastery), surprise=cur_surprise)
                hub.last_event = f"SWARM REPLY '{reply_word}' -> NODE {swarm.peer_id}"
                last_chime_tick = hub.clock.tick_count

            elif not muted and not dreamer.is_dreaming and swarm.node_id == 1:
                energy = float(np.linalg.norm(sensor_vec))
                if was_reprogramming and not hub.worker3.is_reprogramming:
                    audio.speak_word("NEW_MODE", mastery=max(0.65, vocal_mastery), surprise=cur_surprise)
                    spoken_this_frame = "NEW_MODE"
                    last_chime_tick = hub.clock.tick_count
                elif hub.worker3.persona == "PHASOR_SYNTH" and energy > 0.35 and (hub.clock.tick_count - last_chime_tick > 40):
                    audio.speak_phasor_chord(sensor_vec, mode="SYNTH", duration=0.10)
                    last_chime_tick = hub.clock.tick_count
                elif hub.clock.tick_count - last_chime_tick > 240:
                    if status["recall_conf"] > 0.82:
                        label = status["recall_label"]
                        if label in NAMED_LEXICOMS:
                            word = NAMED_LEXICOMS[label]
                            recalled_chain = text_reader.infer_chain(word)
                            if recalled_chain:
                                enriched_vec, d_rec = rule_feedback.compose_rich_vector(recalled_chain, text_reader, status["w1_out"])
                                tail_concept = recalled_chain.split("=>")[-1].strip()
                                coined = audio.speak_state_lexicom(
                                    enriched_vec,
                                    mastery=max(0.65, vocal_mastery),
                                    surprise=cur_surprise,
                                    chain_depth=d_rec,
                                    concept_label=tail_concept,
                                    binder=binder,
                                    text_reader=text_reader,
                                )
                                hub.last_event = f"SPOKE '{coined}' ({recalled_chain})"
                                spoken_this_frame = coined
                                save_needed = True
                            else:
                                audio.speak_word(word, mastery=max(0.55, vocal_mastery), surprise=cur_surprise)
                                hub.last_event = f"LEXICOM '{word}' ({label})"
                                spoken_this_frame = word
                        else:
                            pat_idx = (int(label.split("_")[-1]) - 1) if "_" in label else -1
                            proto_vec = (
                                hub.memory.keys[pat_idx]
                                if 0 <= pat_idx < len(hub.memory.keys)
                                else status["w1_out"]
                            )
                            coined = audio.speak_state_lexicom(
                                proto_vec,
                                mastery=max(0.55, vocal_mastery),
                                surprise=cur_surprise,
                                concept_label=label,
                                binder=binder,
                                text_reader=text_reader,
                            )
                            hub.last_event = f"SPOKE '{coined}' ({label})"
                            spoken_this_frame = coined
                            save_needed = True
                        last_chime_tick = hub.clock.tick_count
                    elif status["surprise"] > 1.65:
                        audio.speak_word("OH_WHAT", mastery=max(0.65, vocal_mastery), surprise=cur_surprise)
                        hub.last_event = "SURPRISE LEXICOM: 'OH WHAT'"
                        spoken_this_frame = "OH_WHAT"
                        last_chime_tick = hub.clock.tick_count

            if mitosis_now or promoted_genome or save_needed:
                flash.save_checkpoint(hub, vocal_mastery, text_reader=text_reader, generation=mitosis.generation)
                if promoted_genome or dream_compressed:
                    trigger_background_audit(quantize_q8_8=True, rollback_on_reject=True, auto_prune=True)
                if hud and hud.fig.canvas.manager:
                    hud.fig.canvas.manager.set_window_title(f"VPL Spatial Computer v2 — Node {swarm.node_id} (GEN-{mitosis.generation})")

            # 6. Ink Calligraphic Ideograms onto Live Scroll & Persistent Journal
            if code_event_glyph:
                g_lbl, g_col = code_event_glyph
                writer.write_glyph(hub.clock.tick_count, g_lbl, status["w1_out"], g_col, hub.last_event)
            elif mitosis_now:
                writer.write_glyph(hub.clock.tick_count, f"MITOSIS:G{mitosis.generation}", status["w1_out"], "#7ee787", hub.last_event)
            elif promoted_genome:
                writer.write_glyph(hub.clock.tick_count, "GENOME_PROMOTED", status["w1_out"], "#7ee787", hub.last_event)
            elif grew_now:
                writer.write_glyph(hub.clock.tick_count, f"GROW:{hub.worker1.active_neurons}N", status["w1_out"], "#e3b341", hub.last_event)
            elif web_or_file_event:
                writer.write_glyph(hub.clock.tick_count, "FORAGE", status["w1_out"], "#79c0ff", web_or_file_event)
            elif inferred_txt:
                glyph_tag = spoken_this_frame if spoken_this_frame else f"INFER:D{chain_depth}"
                writer.write_glyph(hub.clock.tick_count, glyph_tag, sensor_vec, "#79c0ff", hub.last_event)
            elif synced_rule:
                writer.write_glyph(hub.clock.tick_count, "RULE_SYNC", status["w1_out"], "#79c0ff", hub.last_event)
            elif taught_now:
                glyph_tag = spoken_this_frame if spoken_this_frame else "TAUGHT"
                writer.write_glyph(hub.clock.tick_count, glyph_tag, sensor_vec, "#58a6ff", hub.last_event)
            elif absorbed_mem:
                writer.write_glyph(hub.clock.tick_count, "SWARM_SYNC", sensor_vec, "#79c0ff", hub.last_event)
            elif dream_compressed:
                writer.write_glyph(hub.clock.tick_count, "DREAM", display_vec, "#d2a8ff", hub.last_event)
            elif spoken_this_frame:
                col = "#f85149" if spoken_this_frame == "OH_WHAT" else "#3fb950"
                writer.write_glyph(hub.clock.tick_count, spoken_this_frame, sensor_vec, col, hub.last_event)
            elif reply_word:
                writer.write_glyph(hub.clock.tick_count, f"REPLY:{reply_word}", status["w1_out"], "#d2a8ff", hub.last_event)

            # 6b. Step & Render Node 3 Embodied 2D Robotic Arm & Rover Body
            tactile_feedback_vec = None
            if robot_body is not None:
                tactile_vec, reflex_evt = robot_body.step_physics(
                    sensor_vec,
                    status["w1_out"],
                    heard_word=swarm.last_spoken_heard,
                    inferred_txt=inferred_txt or "",
                )
                robot_body.render(generation=mitosis.generation, fitness=current_fitness)
                if reflex_evt:
                    newly_learned_rule = f"{reflex_evt} -> {robot_body.active_skill_name}"
                    hub.step_tick(tactile_vec, reinforce=True)
                    tactile_feedback_vec = tactile_vec
                    writer.write_glyph(hub.clock.tick_count, reflex_evt, tactile_vec, "#7ee787", robot_body.last_reflex_msg)

            # 7. Broadcast VPL 64-bit state + phase + memories/rules + Darwinian genome
            taught_payload = tactile_feedback_vec if tactile_feedback_vec is not None else (sensor_vec if taught_now else None)
            swarm.broadcast_state(
                hub,
                status["w1_out"],
                taught_vec=taught_payload,
                lexicom_spoken=spoken_this_frame,
                learned_rule=newly_learned_rule,
                fitness=current_fitness,
                generation=mitosis.generation,
            )

            was_reprogramming = hub.worker3.is_reprogramming

            # Keep System 2's latest reasoning chain & generated English sentence visible on HUD
            if "[L2" in layer2.latest_thought and not dreamer.is_dreaming:
                hub.last_event = layer2.latest_thought[:66]

            # 8. Render Zero-Lag HDMI HUD & Multimodal Camera Video Overlay
            if hud:
                hud.render(display_vec, status, hub, writer=writer, text_reader=text_reader, mitosis=mitosis)
            if cam:
                cam_caption = binder.step_caption()
                cam.show_vpl_video(cam_frame, vis_bands, status["surprise"], hub.worker3.persona, caption_text=cam_caption)

            if args.headless and frame % 15 == 0:
                print(
                    f"[Node {swarm.node_id} | GEN-{mitosis.generation} | FIT={current_fitness:.2f}] "
                    f"N={hub.worker1.active_neurons}/80000 | e_t={status['surprise']:.2f} | "
                    f"L2_Q8={status['l2_q8_rules']} | {hub.last_event}"
                )
                time.sleep(0.03)

    except KeyboardInterrupt:
        print("\n[VPL HALT] Control vector collapsed to c_T = 0.")
    finally:
        flash.save_checkpoint(hub, vocal_mastery, text_reader=text_reader, generation=mitosis.generation)
        layer2._save_language_memory()
        desktop_reader.close()
        text_reader.close()
        swarm.close()
        audio.close()
        if cam:
            cam.close()

if __name__ == "__main__":
    main()

