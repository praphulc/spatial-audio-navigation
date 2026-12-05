import numpy as np

SAMPLE_RATE = 44100


def generate_3d_spatial_cue(x, y, z, duration=0.15, sample_rate=SAMPLE_RATE):
    """Convert normalized (x, y) and depth (z) into a stereo spatial audio cue."""
    y_norm = (y + 1.0) / 2.0
    frequency = 300.0 + y_norm * 550.0

    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    tone = np.sin(2.0 * np.pi * frequency * t)

    dist = max(0.3, z)
    gain = min(1.0, 0.45 / dist)

    # Apply smoothing for distance-based muffling
    if dist > 1.2:
        kernel_size = int(sample_rate * 0.002)
        kernel_size = max(3, kernel_size | 1)
        kernel = np.ones(kernel_size) / kernel_size
        tone = np.convolve(tone, kernel, mode="same")

    tone *= gain

    # Equal-power stereo panning
    pan = np.clip(x, -1.0, 1.0)
    left_gain = np.cos((pan + 1.0) * np.pi / 4.0)
    right_gain = np.sin((pan + 1.0) * np.pi / 4.0)

    left = tone * left_gain
    right = tone * right_gain
    return np.column_stack((left, right))
