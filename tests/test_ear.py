"""A synthetic announcer over crowd noise, through the same listener the app uses.

Needs `python -m coordinator get-speech` and clips from tests/make_speech_clips.py.
"""

import sys
import time

import numpy as np

sys.path.insert(0, ".")
from coordinator.brain import Brain  # noqa: E402
from coordinator.listen import SAMPLE_RATE, NameFinder, SpeechListener, hear  # noqa: E402
from tests.make_speech_clips import SENTENCES  # noqa: E402

names = NameFinder(Brain().rosters, ("NYG", "DET"))
saved = np.load("data/clips.npz")
clips = [saved[k] for k in saved.files]
speech = np.concatenate([np.r_[clip, np.zeros(11000)] for clip in clips])


def crowd(length: int, seed: int) -> np.ndarray:
    """Noise with more low than high frequencies, swelling and fading."""
    noise = np.random.default_rng(seed).standard_normal(length)
    pitch = np.fft.rfftfreq(length, 1 / SAMPLE_RATE)
    shape = np.where(pitch < 80, 0, 1 / np.sqrt(np.maximum(pitch, 80)))
    noise = np.fft.irfft(np.fft.rfft(noise) * shape, length)
    return noise * (1 + 0.4 * np.sin(np.arange(length) / SAMPLE_RATE * 1.3))


def facts(sentences: list[str]) -> set:
    out = set()
    for sentence in sentences:
        heard = hear(sentence, names, "DET")
        out |= set(heard.cues.items()) | set(heard.injuries) | set(heard.pairs)
        out |= {heard.coverage} - {None}
    return out


heard: list[str] = []
listener = SpeechListener(heard.append)


def listen(noise_db: float, seed: int) -> set:
    """Facts heard with the crowd this many decibels quieter than the announcer."""
    heard.clear()
    noise = crowd(len(speech), seed)
    level = np.sqrt(np.mean(np.concatenate(clips) ** 2) / np.mean(noise**2))
    mix = (speech + noise * level * 10 ** (-noise_db / 20)) * 0.7
    samples = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    for i in range(0, len(samples), 4096):
        listener.add(samples[i : i + 4096].tobytes())
    listener.add(None)
    time.sleep(0.5)
    while not listener.idle:
        time.sleep(0.1)
    return facts(heard)


wanted = facts(SENTENCES)
for noise_db, seeds, least in ((99, 1, 10), (10, 3, 7), (3, 3, 5)):
    results = [listen(noise_db, seed) for seed in range(seeds)]
    kept = [len(got & wanted) for got in results]
    wrong = sum(len(got - wanted) for got in results)
    print(f"sound, crowd {noise_db} dB quieter: kept {kept} of {len(wanted)} facts, {wrong} wrong")
    assert np.mean(kept) >= least and not listener.error
