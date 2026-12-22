import numpy as np

# 3-Formant Vocal Tract Resonators (F1, F2, F3 in Hz) + Bandwidths
VOWEL_FORMANTS = {
    "a": ((730.0, 1090.0, 2440.0), (80.0, 110.0, 170.0)),
    "e": ((530.0, 1840.0, 2480.0), (70.0, 100.0, 160.0)),
    "i": ((270.0, 2290.0, 3010.0), (60.0, 90.0, 150.0)),
    "o": ((570.0, 840.0, 2410.0), (80.0, 100.0, 160.0)),
    "u": ((300.0, 870.0, 2240.0), (65.0, 95.0, 150.0)),
}

# Emergent VPL Consonant-Vowel (CV) Lexicon Grid (8 consonants x 5 vowels = 40 syllables)
VPL_CONSONANTS = ["K", "T", "N", "S", "R", "M", "L", "V"]
VPL_VOWELS = ["a", "e", "i", "o", "u"]

LEXICOM_WORDS = {
    "HELLO": [("h", "e", 0.14, 1.00), ("l", "o", 0.24, 1.18)],
    "YES": [("y", "e", 0.12, 1.10), ("s", "e", 0.11, 1.24)],
    "NO": [("n", "o", 0.22, 0.88)],
    "GOOD": [("g", "u", 0.16, 1.05), ("d", "u", 0.08, 0.96)],
    "OH_WHAT": [("o", "o", 0.16, 0.95), ("w", "a", 0.24, 1.48)],
    "NEW_MODE": [("n", "u", 0.15, 1.02), ("m", "o", 0.22, 1.28)],
}


def _glottal_pulse_train(t: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Generates harmonic-rich glottal pulse train with pitch contour f0(t)."""
    phase = 2.0 * np.pi * np.cumsum(f0) / (1.0 / (t[1] - t[0]))
    pulse = np.zeros_like(t)
    for k in range(1, 16):
        pulse += (1.0 / (k**1.15)) * np.sin(k * phase)
    return pulse


def _biquad_bandpass(x: np.ndarray, freq: float, bw: float, sr: int) -> np.ndarray:
    """2-pole resonant vocal tract formant filter."""
    w0 = 2.0 * np.pi * freq / sr
    r = np.exp(-np.pi * bw / sr)
    b0 = 1.0 - r
    a1 = -2.0 * r * np.cos(w0)
    a2 = r * r
    y = np.zeros_like(x)
    y1, y2 = 0.0, 0.0
    for n in range(len(x)):
        out = b0 * x[n] - a1 * y1 - a2 * y2
        y2, y1 = y1, out
        y[n] = out
    return y


def _render_syllable(
    cons: str,
    vowel: str,
    dur: float,
    pitch_mult: float,
    mastery: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesizes a single Consonant-Vowel (CV) syllable with formant transitions."""
    n_samples = int(sr * dur)
    t = np.linspace(0, dur, n_samples, endpoint=False)
    base_f0 = 132.0 * pitch_mult
    f0 = base_f0 * (1.0 + 0.08 * np.sin(np.pi * t / dur) - 0.05 * (t / dur))

    # Babble jitter decreases as vocal mastery rises (0.0 -> 1.0)
    jitter = (1.0 - mastery) * 14.0 * np.sin(2 * np.pi * 7.5 * t)
    source = _glottal_pulse_train(t, f0 + jitter)

    # Consonant onset shaping (plosives, fricatives, nasals, liquids)
    c_lower = cons.lower()
    c_len = min(int(sr * 0.045), n_samples // 2)
    env = np.sin(np.pi * (t / dur) ** 0.75)
    if c_lower in ("s", "h", "v"):
        noise = rng.normal(0, 0.35 if c_lower == "s" else 0.18, c_len)
        source[:c_len] = source[:c_len] * 0.25 + noise
    elif c_lower in ("k", "t", "g", "d"):
        source[: int(c_len * 0.45)] *= 0.04
        burst = rng.normal(0, 0.45, int(c_len * 0.80) - int(c_len * 0.45))
        source[int(c_len * 0.45) : int(c_len * 0.80)] += burst
    elif c_lower in ("n", "m", "l", "r"):
        env[:c_len] *= np.linspace(0.35, 1.0, c_len)

    # Formant filter bank
    freqs, bws = VOWEL_FORMANTS.get(vowel.lower(), VOWEL_FORMANTS["a"])
    formant_shift = 1.0 + (1.0 - mastery) * 0.14 * np.cos(2 * np.pi * 3.0 * t / dur)
    avg_shift = float(np.mean(formant_shift))
    f1 = _biquad_bandpass(source, freqs[0] * avg_shift, bws[0], sr) * 1.00
    f2 = _biquad_bandpass(source, freqs[1] * avg_shift, bws[1], sr) * 0.65
    f3 = _biquad_bandpass(source, freqs[2] * avg_shift, bws[2], sr) * 0.35

    voiced = (f1 + f2 + f3) * env
    peak = np.max(np.abs(voiced)) + 1e-6
    return (voiced / peak) * (0.28 + 0.14 * mastery)


def _apply_stereo_pan(mono: np.ndarray, node_id: int) -> np.ndarray:
    """Applies spatial stereo panning (Node 1 Left, Node 2 Right, Node 3 Center)."""
    if node_id == 1:
        gain_l, gain_r = 0.90, 0.38
    elif node_id == 2:
        gain_l, gain_r = 0.38, 0.90
    else:
        gain_l, gain_r = 0.72, 0.72
    return np.stack([gain_l * mono, gain_r * mono], axis=-1).astype(np.float32)


def synthesize_word(
    word_key: str,
    mastery: float = 1.0,
    sr: int = 16000,
    node_id: int = 1,
    surprise: float = 0.0,
) -> np.ndarray:
    """Synthesizes a named multi-syllable word in 3-formant stereo."""
    rng = np.random.default_rng(abs(hash(word_key)) % (2**32))
    syllables = LEXICOM_WORDS.get(word_key.upper(), [("n", "a", 0.14, 1.0), ("k", "o", 0.18, 1.1)])
    surprise_glide = 1.0 + min(0.28, surprise * 0.12)
    chunks = []
    gap = np.zeros(int(sr * 0.025), dtype=np.float32)
    for idx, (c, v, dur, p_mult) in enumerate(syllables):
        glide = surprise_glide if idx == len(syllables) - 1 else 1.0
        syl_wave = _render_syllable(c, v, dur, p_mult * glide, mastery, sr, rng)
        chunks.append(syl_wave)
        chunks.append(gap)
    mono = np.concatenate(chunks)
    return _apply_stereo_pan(mono, node_id)


def synthesize_state_lexicom(
    state_vec: np.ndarray,
    mastery: float = 1.0,
    sr: int = 16000,
    node_id: int = 1,
    surprise: float = 0.0,
    chain_depth: int = 1,
    return_word: bool = False,
):
    """
    Maps an 8D VPL sensory/attractor vector deterministically into a 2-to-4 syllable
    Consonant-Vowel proto-word (e.g. 'NA-KU-SO') and synthesizes it in 3-formant stereo.
    Never returns 'SIL' on low-energy vectors so [SPACE] reinforcement always speaks.
    """
    vec = np.asarray(state_vec, dtype=float).flatten()
    if vec.size < 8:
        vec = np.pad(vec, (0, 8 - vec.size))
    else:
        vec = vec[:8]

    # Seed low-energy vectors with a deterministic phase-harmonic projection instead of 'SIL'
    if float(np.linalg.norm(vec)) < 0.08:
        seed_phase = (node_id * 1.13) + (chain_depth * 0.71) + (surprise * 2.37)
        vec = np.abs(np.sin(np.arange(8) * 0.85 + seed_phase)) * 0.45 + 0.12

    n_syllables = int(np.clip(1 + chain_depth, 2, 4))
    seed_val = int(np.sum(np.abs(vec) * np.array([101, 211, 307, 401, 503, 601, 701, 809])))
    rng = np.random.default_rng(seed_val % (2**32))

    spoken_syllables = []
    chunks = []
    gap = np.zeros(int(sr * 0.022), dtype=np.float32)
    surprise_glide = 1.0 + min(0.30, surprise * 0.14)

    for s_idx in range(n_syllables):
        b_c = vec[(s_idx * 2) % 8]
        b_v = vec[(s_idx * 2 + 1) % 8]
        c_idx = int((abs(b_c) * 19.0 + s_idx * 3 + seed_val) % len(VPL_CONSONANTS))
        v_idx = int((abs(b_v) * 23.0 + s_idx * 2 + (seed_val >> 3)) % len(VPL_VOWELS))
        cons = VPL_CONSONANTS[c_idx]
        vowel = VPL_VOWELS[v_idx]
        spoken_syllables.append(f"{cons}{vowel.upper()}")

        dur = 0.11 + 0.03 * (s_idx == n_syllables - 1)
        p_mult = (0.94 + 0.07 * s_idx) * (surprise_glide if s_idx == n_syllables - 1 else 1.0)
        syl_wave = _render_syllable(cons, vowel, dur, p_mult, mastery, sr, rng)
        chunks.append(syl_wave)
        chunks.append(gap)

    proto_word = "-".join(spoken_syllables)
    mono = np.concatenate(chunks)
    stereo = _apply_stereo_pan(mono, node_id)

    if return_word:
        return stereo, proto_word
    return stereo

