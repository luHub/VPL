import numpy as np

VOWEL_FORMANTS: dict[str, tuple[float, float, float]] = {
    "A": (730.0, 1090.0, 2440.0),   # Open warm /a/ ("ah")
    "I": (270.0, 2290.0, 3010.0),   # Bright /i/ ("ee")
    "O": (570.0, 840.0, 2410.0),    # Rounded /o/ ("oh")
    "U": (300.0, 870.0, 2240.0),    # Deep /u/ ("oo")
    "E": (530.0, 1840.0, 2480.0),   # Mid /e/ ("eh")
}

# 8 distinct consonant onsets mapped to the 8 VPL phasor channels (0..7)
CHANNEL_CONSONANTS: list[tuple[str, str]] = [
    ("K", "plosive"),
    ("T", "plosive"),
    ("N", "nasal"),
    ("S", "fricative"),
    ("R", "liquid"),
    ("M", "nasal"),
    ("L", "liquid"),
    ("V", "fricative"),
]

VOWEL_LIST = ["A", "E", "I", "O", "U"]

SEMANTIC_PROFILES: dict[str, tuple[list[float], list[str], list[str], float]] = {
    "HELLO": ([261.6, 329.6, 392.0], ["E", "O", "A"], ["H", "L", "K"], 0.14),
    "YES_READY": ([329.6, 392.0, 523.3], ["E", "I", "A"], ["R", "D", "K"], 0.13),
    "I_SEE_YOU": ([293.7, 392.0, 440.0], ["I", "I", "U"], ["S", "L", "M"], 0.14),
    "SYSTEM_OK": ([392.0, 329.6, 261.6], ["I", "E", "A"], ["S", "T", "K"], 0.13),
    "OH_WHAT": ([246.9, 349.2, 493.9], ["O", "A", "I"], ["N", "V", "K"], 0.16),
    "NEW_MODE": ([261.6, 392.0, 659.3], ["U", "I", "A"], ["M", "N", "T"], 0.15),
}

PENTATONIC_HZ = np.array([220.0, 246.9, 261.6, 293.7, 329.6, 392.0, 440.0, 523.3])

def _apply_stereo_pan(mono: np.ndarray, node_id: int = 1, chorus_ms: float = 9.0, sr: int = 16000) -> np.ndarray:
    if node_id == 1:
        gain_l, gain_r = 0.88, 0.36
    elif node_id == 2:
        gain_l, gain_r = 0.36, 0.88
    else:
        gain_l, gain_r = 0.65, 0.65

    delay_samples = max(1, int(sr * (chorus_ms / 1000.0)))
    delayed = np.pad(mono, (delay_samples, 0))[: len(mono)]
    left = gain_l * mono + 0.14 * delayed
    right = gain_r * delayed + 0.14 * mono
    stereo = np.stack([left, right], axis=-1)
    return np.clip(stereo, -0.95, 0.95).astype(np.float32)

def _render_cv_syllable(
    f0_start: float,
    f0_end: float,
    vowel: str,
    consonant_type: str,
    duration: float,
    mastery: float = 0.8,
    surprise: float = 0.0,
    sr: int = 16000,
) -> np.ndarray:
    """Synthesizes a Consonant-Vowel (CV) syllable with acoustic onset shaping + 3 vowel formants."""
    n_samples = max(24, int(sr * duration))
    t = np.linspace(0.0, duration, n_samples, endpoint=False)

    vib_depth = min(0.035, 0.008 + 0.015 * surprise)
    vibrato = 1.0 + vib_depth * np.sin(2.0 * np.pi * 5.8 * t)
    f0_curve = np.linspace(f0_start, f0_end, n_samples) * vibrato
    phase = 2.0 * np.pi * np.cumsum(f0_curve) / sr

    glottal = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.18 * np.sin(3.0 * phase)
        + 0.10 * np.sin(4.0 * phase)
    )

    rng = np.random.default_rng(int(f0_start * 100 + len(consonant_type) * 31) % 9973)
    breath = rng.normal(0.0, 0.11 * (1.0 - 0.75 * mastery), size=n_samples)
    excitation = glottal + breath

    f1, f2, f3 = VOWEL_FORMANTS.get(vowel.upper(), VOWEL_FORMANTS["A"])
    sharpness = 0.55 + 0.45 * float(np.clip(mastery, 0.0, 1.0))

    formant_wave = np.zeros(n_samples, dtype=float)
    avg_f0 = max(80.0, 0.5 * (f0_start + f0_end))
    for f_res, amp in ((f1, 0.55), (f2, 0.32 * sharpness), (f3, 0.16 * sharpness)):
        harmonic_idx = max(1, int(round(f_res / avg_f0)))
        formant_wave += amp * np.sin(harmonic_idx * phase)

    raw = 0.45 * excitation + 0.55 * formant_wave

    # Shape the first ~18ms to articulate the consonant onset
    onset_len = min(int(0.018 * sr), n_samples // 4)
    if onset_len > 2:
        if consonant_type == "plosive":
            # Crisp transient burst (K, T)
            burst = rng.normal(0.0, 0.35, size=onset_len) * np.linspace(1.0, 0.1, onset_len)
            raw[:onset_len] = 0.35 * raw[:onset_len] + burst
        elif consonant_type == "fricative":
            # Soft airy hiss (S, V)
            hiss = rng.normal(0.0, 0.25, size=onset_len) * np.sin(np.pi * np.arange(onset_len) / onset_len)
            raw[:onset_len] = 0.45 * raw[:onset_len] + hiss
        elif consonant_type in ("nasal", "liquid"):
            # Warm resonant hum glide (N, M, L, R)
            hum = 0.40 * np.sin(2.0 * np.pi * 210.0 * np.arange(onset_len) / sr)
            raw[:onset_len] = 0.60 * raw[:onset_len] + hum

    attack = min(int(0.14 * n_samples), int(0.018 * sr))
    release = min(int(0.26 * n_samples), int(0.042 * sr))
    env = np.ones(n_samples, dtype=float)
    if attack > 0:
        env[:attack] = 0.5 * (1.0 - np.cos(np.pi * np.arange(attack) / attack))
    if release > 0:
        env[-release:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(release) / release))

    return 0.24 * raw * env

def synthesize_word(
    word_key: str,
    mastery: float = 1.0,
    sr: int = 16000,
    node_id: int = 1,
    surprise: float = 0.0,
) -> np.ndarray:
    freqs, vowels, cons, syl_dur = SEMANTIC_PROFILES.get(
        word_key.upper(),
        ([261.6, 329.6, 392.0], ["A", "E", "I"], ["K", "R", "N"], 0.13),
    )

    glide_mult = 1.0 + min(0.28, 0.14 * surprise)
    syllables = []
    for idx, (f_base, vow, c_let) in enumerate(zip(freqs, vowels, cons)):
        f_end = f_base * (glide_mult if idx == len(freqs) - 1 else 1.03)
        c_type = "fricative" if c_let in ("S", "V", "H") else ("nasal" if c_let in ("N", "M", "L", "R") else "plosive")
        syllables.append(
            _render_cv_syllable(f_base, f_end, vow, c_type, syl_dur, mastery=mastery, surprise=surprise, sr=sr)
        )

    mono = np.concatenate(syllables)
    return _apply_stereo_pan(mono, node_id=node_id, sr=sr)

def decode_state_word(state_vec: np.ndarray, chain_depth: int = 1) -> tuple[str, list[tuple[int, str, str, str]]]:
    """Deterministically translates an 8D state vector into a multi-syllable VPL proto-word (e.g. 'NO-SO-KA')."""
    vec = np.abs(np.nan_to_num(state_vec[:8], nan=0.0))
    if float(np.sum(vec)) < 1e-6:
        vec = np.array([0.5, 0.3, 0.7, 0.2, 0.4, 0.6, 0.3, 0.5])

    num_notes = min(5, max(3, chain_depth + 1))
    top_indices = np.argsort(vec)[::-1][:num_notes]

    tokens: list[str] = []
    specs: list[tuple[int, str, str, str]] = []
    for step, ch_idx in enumerate(top_indices):
        ch = int(ch_idx) % 8
        c_letter, c_type = CHANNEL_CONSONANTS[ch]
        # Quantize channel energy + step offset into 5 distinct vowels (40 unique CV syllables)
        energy_bin = int(round(float(vec[ch]) * 7.0))
        vow = VOWEL_LIST[(ch + energy_bin + step) % len(VOWEL_LIST)]
        tokens.append(f"{c_letter}{vow}")
        specs.append((ch, vow, c_type, f"{c_letter}{vow}"))

    return "-".join(tokens), specs

def synthesize_state_lexicom(
    state_vec: np.ndarray,
    mastery: float = 1.0,
    sr: int = 16000,
    node_id: int = 1,
    surprise: float = 0.0,
    chain_depth: int = 1,
    return_word: bool = False,
):
    """Generates an expressive stereo CV vocal phrase; optionally returns (stereo_audio, spoken_word)."""
    spoken_word, specs = decode_state_word(state_vec, chain_depth=chain_depth)
    syl_dur = 0.11 if len(specs) >= 4 else 0.13

    syllables = []
    for step, (ch, vow, c_type, _) in enumerate(specs):
        f_start = float(PENTATONIC_HZ[ch])
        inflection = (1.0 + min(0.30, 0.16 * surprise)) if step == len(specs) - 1 else 1.04
        syllables.append(
            _render_cv_syllable(
                f_start,
                f_start * inflection,
                vow,
                c_type,
                syl_dur,
                mastery=mastery,
                surprise=surprise,
                sr=sr,
            )
        )

    mono = np.concatenate(syllables)
    stereo = _apply_stereo_pan(mono, node_id=node_id, sr=sr)
    if return_word:
        return stereo, spoken_word
    return stereo

