import argparse
import time
import numpy as np
from .hub_router import HubStarRouter
from .vision_io import CameraVisionIO
from .voice_synth import synthesize_word
from .flash_storage import QSPIFlashStorage
from .dream_engine import DreamConsolidator

try:
    import sounddevice as sd
    HAS_AUDIO = True
except (ImportError, OSError):
    HAS_AUDIO = False

VOCAB_LIST = ["HELLO", "YES_READY", "I_SEE_YOU", "SYSTEM_OK", "NEW_MODE"]


class AudioReflexIO:
    """Multi-word VPL Formant Speech Synthesizer & Spatial Gesture Synth."""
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
        if not HAS_AUDIO:
            return
        wave = synthesize_word(word_key, mastery=mastery, sr=16000)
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
    parser.add_argument("--headless", action="store_true", help="Run without GUI/camera windows")
    parser.add_argument("--inject-hello", action="store_true", help="Inject synthetic 'Hello' burst")
    parser.add_argument("--quantize", choices=["float", "q8.8"], default="float")
    args = parser.parse_args()

    hub = HubStarRouter(q88=(args.quantize == "q8.8"))
    flash = QSPIFlashStorage()
    dreamer = DreamConsolidator(idle_threshold_ticks=140)
    vocal_mastery = flash.load_checkpoint(hub)

    audio = AudioReflexIO(use_mic=not args.headless)
    cam = CameraVisionIO() if not args.headless else None
    hud = (
        None
        if args.headless
        else __import__("spatial_computer.sim.hud_display", fromlist=["ZeroLagHDMIHUD"]).ZeroLagHDMIHUD()
    )

    hello_countdown = 12 if args.inject_hello else 0
    last_chime_tick = -300
    muted = False
    was_reprogramming = False
    status = None
    steps = 120 if args.headless else 10**9

    try:
        for frame in range(steps):
            reinforce = False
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
                    vocal_mastery = flash.erase_flash(hub)
                elif key == "d":
                    dreamer.quiet_ticks = dreamer.idle_threshold_ticks
                    dreamer.is_dreaming = True
                    hub.last_event = "ENTERING FORCED REM DREAM CYCLE..."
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

            is_self_speaking = (hub.clock.tick_count - last_chime_tick) < 180
            if hello_countdown > 0:
                audio_vec = np.array([0.9, 1.1, 0.7, 0.4, 0.8, 0.3, 0.2, 0.5]) + np.random.normal(0, 0.15, 8)
                hello_countdown -= 1
            elif audio.stream is not None and not is_self_speaking:
                audio_vec = audio.latest_bands
            else:
                audio_vec = np.zeros(8)

            vis_bands, cam_frame = cam.read_visual_bands() if cam else (np.zeros(8), None)
            sensor_vec = np.maximum(audio_vec, vis_bands)

            raw_energy = float(np.linalg.norm(sensor_vec))
            dreamer.update_idle_state(
                status["surprise"] if status is not None else 0.0,
                raw_energy,
                len(hub.memory.keys) > 0,
            )

            save_needed = reinforce
            display_vec = sensor_vec
            for _ in range(16):
                if dreamer.is_dreaming:
                    dream_vec, did_compress = dreamer.dream_step(hub)
                    display_vec = dream_vec
                    status = hub.step_tick(dream_vec, reinforce=True)
                    if did_compress:
                        save_needed = True
                else:
                    status = hub.step_tick(sensor_vec, reinforce=reinforce)
                reinforce = False

            if save_needed:
                flash.save_checkpoint(hub, vocal_mastery)

            if not muted and not dreamer.is_dreaming:
                energy = float(np.linalg.norm(sensor_vec))
                if was_reprogramming and not hub.worker3.is_reprogramming:
                    audio.speak_word("NEW_MODE", mastery=max(0.65, vocal_mastery))
                    last_chime_tick = hub.clock.tick_count
                elif hub.worker3.persona == "PHASOR_SYNTH" and energy > 0.35 and (hub.clock.tick_count - last_chime_tick > 40):
                    audio.speak_phasor_chord(sensor_vec, mode="SYNTH", duration=0.10)
                    last_chime_tick = hub.clock.tick_count
                elif hub.clock.tick_count - last_chime_tick > 240:
                    if status["recall_conf"] > 0.82:
                        label = status["recall_label"]
                        pat_num = int(label.split("_")[-1]) - 1 if "_" in label else 0
                        word = VOCAB_LIST[pat_num % len(VOCAB_LIST)]
                        audio.speak_word(word, mastery=max(0.55, vocal_mastery))
                        hub.last_event = f"SPEAKING '{word}' ({label} | {int(vocal_mastery*100)}%)"
                        last_chime_tick = hub.clock.tick_count
                    elif status["surprise"] > 1.65:
                        audio.speak_word("OH_WHAT", mastery=max(0.65, vocal_mastery))
                        hub.last_event = "SURPRISE SPEECH: 'OH WHAT'"
                        last_chime_tick = hub.clock.tick_count

            was_reprogramming = hub.worker3.is_reprogramming

            if hud:
                hud.render(display_vec, status, hub)
            if cam:
                cam.show_vpl_video(cam_frame, vis_bands, status["surprise"], hub.worker3.persona)

            if args.headless and frame % 15 == 0:
                print(
                    f"[Tick {hub.clock.tick_count:04d}] e_t={status['surprise']:.2f} | "
                    f"W3={hub.worker3.persona} (flash={hub.worker3.is_reprogramming}) | {hub.last_event}"
                )
                time.sleep(0.03)

    except KeyboardInterrupt:
        print("\n[VPL HALT] Control vector collapsed to c_T = 0.")
    finally:
        flash.save_checkpoint(hub, vocal_mastery)
        audio.close()
        if cam:
            cam.close()


if __name__ == "__main__":
    main()

