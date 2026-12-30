"""Makes the announcer clips for test_ear.py.

Needs sherpa-onnx older than 2.0 and the vits-piper-en_US-ryan-medium voice in data/.
"""

import numpy as np

VOICE = "data/vits-piper-en_US-ryan-medium"
SENTENCES = [
    "Third and one for Detroit. Goff in the shotgun, Gibbs to his left.",
    "Eight in the box for the Giants, and they are showing zone coverage.",
    "Phillips on Saint Brown out wide, man to man.",
    "Andru Phillips lined up across from Jameson Williams.",
    "LaPorta covered by Reese on the near side.",
    "Amon-Ra Saint Brown is shaken up on the play.",
    "Detroit goes no huddle, Goff under center.",
]


def resample(sound: np.ndarray, rate: int, to: int = 16_000) -> np.ndarray:
    length = int(len(sound) * to / rate)
    return np.interp(np.arange(length) * rate / to, np.arange(len(sound)), sound)


def main() -> None:
    import sherpa_onnx

    voice = sherpa_onnx.OfflineTtsVitsModelConfig(
        model=VOICE + "/en_US-ryan-medium.onnx",
        tokens=VOICE + "/tokens.txt",
        data_dir=VOICE + "/espeak-ng-data",
    )
    model = sherpa_onnx.OfflineTtsModelConfig(vits=voice, num_threads=3)
    speaker = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model))
    spoken = [speaker.generate(sentence, speed=1.15) for sentence in SENTENCES]
    np.savez("data/clips.npz", *[resample(np.array(s.samples), s.sample_rate) for s in spoken])


if __name__ == "__main__":
    main()
