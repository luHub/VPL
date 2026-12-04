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

try:
    import sounddevice as sd
    HAS_AUDIO = True
except (ImportError, OSError):
    HAS_AUDIO = False

NAMED_LEXICOMS = {
    "PATTERN_1": "HELLO",
    "PATTERN_2": "YES_READY",
    "PATTERN_3": "I_SEE_YOU",
    "PATTERN_4": "SYSTEM_OK",
}


class AudioReflexIO:
    """VPL Phasor Lexicom Synthesizer & Spatial Gesture Synth."""
    def __init__(self, use_mic: bool = True):
        self.latest_bands = np.zeros(8)
        self.noise_floor = np.full(8, 0.08, dtype=float)
        self.calib_blocks = 40
        self.stream = None
        self.scale_hz = np.array([261.6, 311.1, 349.2, 392.0, 466.2, 523.3, 622.3, 784.0])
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

    def speak_word(self, word_key: str, mastery: float = 1.0):
        """Plays a named semantic VPL phasor lexicom."""
        if not HAS_AUDIO:
            return
        wave = synthesize_word(word_key, mastery=mastery, sr=16000)
        try:
            sd.play(wave, samplerate=16000, blocking=False)
        except Exception:
            pass

    def speak_state_lexicom(self, state_vec: np.ndarray, mastery: float = 1.0):
        """Plays a custom 3-note lexicom generated directly from an 8D VPL state vector."""
        if not HAS_AUDIO:
            return
        wave = synthesize_state_lexicom(state_vec, mastery=mastery, sr=16000)
        try:
            sd.play(wave, samplerate=16000, blocking=False)
        except Exception:
            pass

    def speak_phasor_chord(self, sensor_vec: np.ndarray, mode: str = "SYNTH", duration: float = 0.12):
        if not HAS_AUDIO:
            return
        dom_idx = int(np.argmax(sensor_vec))
        base_f = self.scale_hz[dom_idx]
        t = np.linspace(0, duration, int(16000 * duration), endpoint=False)
        env = np.sin(np.pi * t / duration)
        wave = (
            np.sin(2 * np.pi * base_f * t)
            + 0.35 * np.sin(2 * np.pi * (base_f * 2.0) * t)
        ) * env
        try:
            sd.play((0.12 * wave).astype(np.float32), samplerate=16000, blocking=False)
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
    parser = argparse.ArgumentParser(description="VPL Spatial Computer Simulator")
    parser.add_argument("--node", type=int, default=1, choices=[1, 2], help="Swarm Node ID (1 or 2)")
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
    mitosis = VPLMitosisEngine(generation=args.gen)
    vocal_mastery = flash.load_checkpoint(hub, text_reader=text_reader)

    print(
        f"[VPL NODE {swarm.node_id} | GEN-{mitosis.generation}] "
        "Commands: 'BIND <WORD>', 'A -> B', 'LEARN_CODE <file.py>', 'DEEP <url>', 'RULES', 'SAVE', 'MITOSIS'"
    )

    use_hw_sensors = (not args.headless) and (not args.child) and (swarm.node_id == 1)
    audio = AudioReflexIO(use_mic=use_hw_sensors)
    cam = CameraVisionIO() if use_hw_sensors else None
    hud = (
        None
        if args.headless
        else __import__("spatial_computer.sim.hud_display", fromlist=["ZeroLagHDMIHUD"]).ZeroLagHDMIHUD()
    )
    if hud and hud.fig.canvas.manager:
        hud.fig.canvas.manager.set_window_title(f"VPL Spatial Computer — Node {swarm.node_id} (GEN-{mitosis.generation})")

    hello_countdown = 12 if args.inject_hello else 0
    last_chime_tick = -300
    last_gesture_infer_tick = -300
    muted = False
    was_reprogramming = False
    status = None
    latest_hw_vec = np.zeros(8)
    steps = 120 if args.headless else 10**9

    try:
        for frame in range(steps):
            reinforce = False
            grew_now = False
            mitosis_now = False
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
                    vocal_mastery = flash.erase_flash(hub, text_reader=text_reader)
                elif key == "d":
                    dreamer.quiet_ticks = dreamer.idle_threshold_ticks
                    dreamer.is_dreaming = True
                    hub.last_event = "ENTERING FORCED REM DREAM CYCLE..."
                elif key == "g":
                    target_child = 2 if swarm.node_id == 1 else 1
                    mitosis.spawn_mutated_child(hub, vocal_mastery, text_reader=text_reader, target_node=target_child)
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
            newly_learned_rule = None
            web_or_file_event = None

            if raw_read:
                upper_read = raw_read.strip().upper()
                if upper_read in ("SAVE", "SAVE RULES"):
                    flash.save_checkpoint(hub, vocal_mastery, text_reader=text_reader)
                    hub.last_event = f"SAVED {len(text_reader.rule_graph)} RULES TO FLASH & JSON"
                    binder.set_video_caption(hub.last_event, ttl=45)
                    print(f"[VPL NODE {swarm.node_id}] Saved {len(text_reader.rule_graph)} rules -> {flash.rules_json_path}")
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
                        mitosis.spawn_mutated_child(hub, vocal_mastery, text_reader=text_reader, target_node=target_child)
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

            if inferred_txt and not web_or_file_event:
                hub.last_event = f"INFERRED: {inferred_txt}"
                binder.set_video_caption(inferred_txt, ttl=55)
                reinforce = True
                if inferred_txt.startswith("LEARNED RULE: "):
                    newly_learned_rule = inferred_txt.replace("LEARNED RULE: ", "", 1)

            local_vec = np.maximum(latest_hw_vec, text_vec)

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
            # 4. Execute 16 internal phasor ticks per frame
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

            if save_needed:
                flash.save_checkpoint(hub, vocal_mastery, text_reader=text_reader)

            # 5. Lexicom Speech & Swarm Call-and-Response
            spoken_this_frame = None
            reply_word = swarm.step_reply_timer()

            if (mitosis_now or promoted_genome) and not muted:
                audio.speak_word("NEW_MODE", mastery=max(0.75, vocal_mastery))
                spoken_this_frame = "NEW_MODE"
                last_chime_tick = hub.clock.tick_count

            elif inferred_txt and not web_or_file_event and not muted:
                audio.speak_state_lexicom(sensor_vec, mastery=max(0.75, vocal_mastery))
                spoken_this_frame = "INFER"
                last_chime_tick = hub.clock.tick_count
                print(f"[VPL NODE {swarm.node_id} INFERENCE] {inferred_txt}")

            elif taught_now and not muted:
                audio.speak_state_lexicom(sensor_vec, mastery=max(0.65, vocal_mastery))
                spoken_this_frame = "HELLO"
                last_chime_tick = hub.clock.tick_count

            elif reply_word and not muted and not dreamer.is_dreaming:
                audio.speak_word(reply_word, mastery=max(0.65, vocal_mastery))
                hub.last_event = f"SWARM REPLY '{reply_word}' -> NODE {swarm.peer_id}"
                last_chime_tick = hub.clock.tick_count

            elif not muted and not dreamer.is_dreaming and swarm.node_id == 1:
                energy = float(np.linalg.norm(sensor_vec))
                if was_reprogramming and not hub.worker3.is_reprogramming:
                    audio.speak_word("NEW_MODE", mastery=max(0.65, vocal_mastery))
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
                            audio.speak_word(word, mastery=max(0.55, vocal_mastery))
                            hub.last_event = f"LEXICOM '{word}' ({label})"
                            spoken_this_frame = word
                        else:
                            pat_idx = (int(label.split("_")[-1]) - 1) if "_" in label else -1
                            proto_vec = (
                                hub.memory.keys[pat_idx]
                                if 0 <= pat_idx < len(hub.memory.keys)
                                else status["w1_out"]
                            )
                            audio.speak_state_lexicom(proto_vec, mastery=max(0.55, vocal_mastery))
                            hub.last_event = f"STATE LEXICOM ({label})"
                            spoken_this_frame = "STATE_LEX"
                        last_chime_tick = hub.clock.tick_count
                    elif status["surprise"] > 1.65:
                        audio.speak_word("OH_WHAT", mastery=max(0.65, vocal_mastery))
                        hub.last_event = "SURPRISE LEXICOM: 'OH WHAT'"
                        spoken_this_frame = "OH_WHAT"
                        last_chime_tick = hub.clock.tick_count

            # 6. Ink Calligraphic Ideograms onto Live Scroll & Persistent Journal
            if mitosis_now:
                writer.write_glyph(hub.clock.tick_count, f"MITOSIS:G{mitosis.generation+1}", status["w1_out"], "#7ee787", hub.last_event)
            elif promoted_genome:
                writer.write_glyph(hub.clock.tick_count, "GENOME_PROMOTED", status["w1_out"], "#7ee787", hub.last_event)
            elif grew_now:
                writer.write_glyph(hub.clock.tick_count, f"GROW:{hub.worker1.active_neurons}N", status["w1_out"], "#e3b341", hub.last_event)
            elif web_or_file_event:
                writer.write_glyph(hub.clock.tick_count, "FORAGE", status["w1_out"], "#79c0ff", web_or_file_event)
            elif inferred_txt:
                writer.write_glyph(hub.clock.tick_count, "INFER", sensor_vec, "#79c0ff", inferred_txt)
            elif synced_rule:
                writer.write_glyph(hub.clock.tick_count, "RULE_SYNC", status["w1_out"], "#79c0ff", hub.last_event)
            elif taught_now:
                writer.write_glyph(hub.clock.tick_count, "TAUGHT", sensor_vec, "#58a6ff", hub.last_event)
            elif absorbed_mem:
                writer.write_glyph(hub.clock.tick_count, "SWARM_SYNC", sensor_vec, "#79c0ff", hub.last_event)
            elif dream_compressed:
                writer.write_glyph(hub.clock.tick_count, "DREAM", display_vec, "#d2a8ff", hub.last_event)
            elif spoken_this_frame:
                col = "#f85149" if spoken_this_frame == "OH_WHAT" else "#3fb950"
                writer.write_glyph(hub.clock.tick_count, spoken_this_frame, status["w1_out"], col, hub.last_event)
            elif reply_word:
                writer.write_glyph(hub.clock.tick_count, f"REPLY:{reply_word}", status["w1_out"], "#d2a8ff", hub.last_event)

            # 7. Broadcast VPL 64-bit state + phase + memories/rules + Darwinian genome
            swarm.broadcast_state(
                hub,
                status["w1_out"],
                taught_vec=sensor_vec if taught_now else None,
                lexicom_spoken=spoken_this_frame,
                learned_rule=newly_learned_rule,
                fitness=current_fitness,
                generation=mitosis.generation,
            )

            was_reprogramming = hub.worker3.is_reprogramming

            # 8. Render Zero-Lag HDMI HUD & Multimodal Camera Video Overlay
            if hud:
                hud.render(display_vec, status, hub, writer=writer, text_reader=text_reader, mitosis=mitosis)
            if cam:
                cam_caption = binder.step_caption()
                cam.show_vpl_video(cam_frame, vis_bands, status["surprise"], hub.worker3.persona, caption_text=cam_caption)

            if args.headless and frame % 15 == 0:
                print(
                    f"[Node {swarm.node_id} | GEN-{mitosis.generation} | FIT={current_fitness:.2f}] "
                    f"N={hub.worker1.active_neurons}/80000 | e_t={status['surprise']:.2f} | {hub.last_event}"
                )
                time.sleep(0.03)

    except KeyboardInterrupt:
        print("\n[VPL HALT] Control vector collapsed to c_T = 0.")
    finally:
        flash.save_checkpoint(hub, vocal_mastery, text_reader=text_reader)
        desktop_reader.close()
        text_reader.close()
        swarm.close()
        audio.close()
        if cam:
            cam.close()


if __name__ == "__main__":
    main()

