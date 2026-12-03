import numpy as np

# Semantic Lexicom Motifs: list of (freq_hz, glide_ratio, duration_sec, harmonic_richness)
LEXICOM_MOTIFS = {
    "HELLO": [           # Rising welcoming 3-note triad (C5 -> E5 -> G5)
        (523.25, 1.00, 0.09, 0.35),
        (659.25, 1.00, 0.09, 0.45),
        (783.99, 1.04, 0.16, 0.55),
    ],
    "YES_READY": [       # Confident affirmative fifth jump (D5 -> A5 -> D6)
        (587.33, 1.00, 0.08, 0.40),
        (880.00, 1.00, 0.10, 0.50),
        (1174.66, 1.00, 0.15, 0.35),
    ],
    "I_SEE_YOU": [       # Gentle inquisitive call-and-response (G4 -> D5 -> B4)
        (392.00, 1.02, 0.11, 0.45),
        (587.33, 0.98, 0.12, 0.55),
        (493.88, 1.00, 0.18, 0.40),
    ],
    "SYSTEM_OK": [       # Crisp crystalline arpeggio (C5 -> G5 -> B5 -> C6)
        (523.25, 1.00, 0.07, 0.30),
        (783.99, 1.00, 0.07, 0.35),
        (987.77, 1.00, 0.07, 0.40),
        (1046.50, 1.00, 0.14, 0.30),
    ],
    "NEW_MODE": [        # Shimmering phase-shift sweep (Silicon persona swap)
        (440.00, 1.50, 0.14, 0.65),
        (659.25, 1.33, 0.18, 0.50),
    ],
    "OH_WHAT": [         # Quick surprised pitch-bend chirp
        (493.88, 1.65, 0.11, 0.70),
        (880.00, 1.15, 0.12, 0.55),
    ],
}

# Pentatonic harmonic scale mapped to the 8 VPL latent channels
PENTATONIC_HZ = np.array([261.63, 311.13, 349.23, 392.00, 466.16, 523.25, 622.25, 783.99])


def _render_motif(motif: list[tuple[float, float, float, float]], mastery: float, sr: int) -> np.ndarray:
    """Renders a sequence of coupled complex phasor notes into a clean audio waveform."""
    clarity = float(np.clip(mastery, 0.35, 1.0))
    segments = []

    for f_start, glide, dur, richness in motif:
        n = int(sr * dur)
        t = np.linspace(0, dur, n, endpoint=False)

        # Smooth percussive bell/phasor envelope
        attack = np.minimum(1.0, t / 0.012)
        decay = np.exp(-t * (4.5 / max(dur, 0.08)))
        env = attack * decay

        # Instantaneous frequency trajectory (complex phasor phase accumulation)
        freq_t = np.linspace(f_start, f_start * glide, n)
        phase = 2.0 * np.pi * np.cumsum(freq_t) / sr

        # Fundamental + octave + fifth overtones scaled by learned mastery
        wave = (
            np.sin(phase)
            + (richness * clarity) * np.sin(2.0 * phase)
            + (0.25 * richness * clarity) * np.sin(3.0 * phase)
        ) * env

        segments.append(wave)
        segments.append(np.zeros(int(sr * 0.022)))  # Crisp inter-note gap

    full_wave = np.concatenate(segments)
    peak = float(np.max(np.abs(full_wave))) + 1e-8
    return (0.26 * full_wave / peak).astype(np.float32)


def synthesize_word(word_key: str, mastery: float = 1.0, sr: int = 16000) -> np.ndarray:
    """Synthesizes a named semantic VPL phasor lexicom."""
    motif = LEXICOM_MOTIFS.get(word_key, LEXICOM_MOTIFS["HELLO"])
    return _render_motif(motif, mastery=mastery, sr=sr)


def synthesize_state_lexicom(state_vec: np.ndarray, mastery: float = 1.0, sr: int = 16000) -> np.ndarray:
    """Generates a custom 3-note lexicom directly from the top 3 active channels of an 8D VPL vector."""
    vec = np.abs(np.asarray(state_vec, dtype=float))[:8]
    if np.max(vec) < 1e-4:
        return synthesize_word("HELLO", mastery=mastery, sr=sr)

    top_indices = np.argsort(vec)[-3:][::-1]
    motif = []
    for rank, idx in enumerate(top_indices):
        amp = float(np.clip(vec[idx], 0.2, 1.5))
        freq = float(PENTATONIC_HZ[idx])
        glide = 1.0 + (0.04 if rank == 2 else 0.0)
        dur = 0.085 if rank < 2 else 0.15
        richness = float(np.clip(0.30 + 0.25 * amp, 0.30, 0.70))
        motif.append((freq, glide, dur, richness))

    return _render_motif(motif, mastery=mastery, sr=sr)

