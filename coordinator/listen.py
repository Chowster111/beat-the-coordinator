"""Broadcast talk to football facts, and broadcast sound to text.

Speech recognition runs on this computer and needs no account.
"""

from __future__ import annotations

import difflib
import os
import queue
import re
import tarfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .models import Heard, Player

SPEECH_FOLDER = Path(__file__).parent / "downloads"
SPEECH_MODEL = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
SAMPLE_RATE = 16000

CUE_PHRASES = [
    (r"\bshot ?gun\b|\bpistol\b", dict(shotgun=1, under=0)),
    (r"\bunder center\b", dict(shotgun=0, under=1)),
    (
        r"\bempty (backfield|set|formation)\b|\bempties the backfield\b|\bfive wide\b",
        dict(shotgun=1, under=0, bf=0),
    ),
    (r"\bno[- ]huddle\b|\bhurry[- ]?up\b", dict(no_huddle=1)),
    (r"\b(in motion|motions?|motioning)\b", dict(mot=1)),
    (r"\bi[- ]formation\b", dict(shotgun=0, under=1, bf=2)),
    (r"\b(stacked|loaded) box\b", dict(box=8)),
]
NUMBERS = dict(five=5, six=6, seven=7, eight=8, nine=9)
BOX = (
    r"\b(five|six|seven|eight|nine|[5-9])[- ]?(?:men|man|guys|defenders)? ?in the box\b"
    r"|\b(five|six|seven|eight|nine)[- ]man box\b"
)
HURT = (
    r"\b(injur\w*|hurt|shaken up|down on the (field|turf|play)|helped off|carted|limping"
    r"|medical tent|locker room|questionable to return|doubtful to return"
    r"|out for the (game|rest))\b"
)
NOT_HURT = r"\b(not|no|isn.t|wasn.t) (injured|hurt)\b"
MAN = (
    r"\bman[- ]to[- ]man\b|\bman coverage\b|\bpress[- ]man\b|\bin man\b"
    r"|\bcover[- ](zero|one|0|1)\b|\bman[- ]under\b"
)
ZONE = (  # "inside zone" is a run, "end zone" is a place
    r"(?<!inside )(?<!outside )(?<!split )(?<!wide )(?<!mid )(?<!end )(?<!red )"
    r"\bzone (coverage|look|defense)\b|\b(in|playing|to) (a )?(soft )?zone\b"
    r"|\bcover[- ](two|three|four|six|2|3|4|6)\b|\btampa[- ](two|2)\b|\bquarters coverage\b"
)
# Words between a defender and a receiver that mean one is on the other.
LINK = re.compile(
    r"^(is |are |'s |has |will |gonna |going to |be |been |lined up |line up |lines up |right "
    r"|out |there |again |it's |man to man |one on one |one-on-one |the |job |of |matchup )*"
    r"(on|over|across from|covering|covers|guarding|guards|guarded by|covered by|shadowing"
    r"|shadows|shadowed by|match(ed)? up (with|against|on)|matches up (with|against)"
    r"|line[ds]? up (against|across from|over|on)|working against"
    r"|one[- ]on[- ]one (with|against)|man[- ]to[- ]man (with|on|against)|against"
    r"|traveling with|following|draws|gets|versus|vs)"
    r"( the| rookie| veteran| cornerback| corner| safety| linebacker| receiver"
    r"| wide receiver| tight end| running back)*$"
)


def letters(word: str) -> str:
    return re.sub(r"[^a-z]", "", word.lower())


def similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


@dataclass(frozen=True)
class Entry:
    player: Player
    team: str
    first: str


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    players: tuple[Entry, ...]  # more than one when both teams have the surname

    def on(self, team: str, groups: tuple[str, ...], same: bool = True) -> Optional[str]:
        for entry in self.players:
            if (entry.team == team) == same and entry.player.group in groups:
                return entry.player.name
        return None


class NameFinder:
    """Finds players in a sentence, forgiving small speech-to-text slips.

    by_surname maps a surname, as a tuple of words, to everyone who has it.
    """

    def __init__(self, rosters: dict[str, list[Player]], teams: tuple[str, str]):
        self.by_surname: dict[tuple[str, ...], list[Entry]] = {}
        for team in teams:
            for player in rosters.get(team, []):
                bare = re.sub(r"\b(Jr|Sr|II|III|IV)\b\.?", "", player.name)
                words = [w for w in map(letters, bare.split()) if w]
                if len(words) > 1:
                    entry = Entry(player, team, words[0])
                    self.by_surname.setdefault(tuple(words[1:]), []).append(entry)
        self.longest = max(map(len, self.by_surname), default=1)

    @staticmethod
    def _choose(entries: list[Entry], word_before: str) -> tuple[Entry, ...]:
        """At most one player per team; shared surnames need a clear regular."""

        def first_name_matches(e):
            return word_before == e.first or (
                len(word_before) > 3 and similar(word_before, e.first) > 0.8
            )

        entries = [e for e in entries if word_before and first_name_matches(e)] or entries
        chosen = []
        for team in sorted({e.team for e in entries}):
            ranked = sorted((e for e in entries if e.team == team), key=lambda e: -e.player.usage)
            if len(ranked) == 1 or ranked[0].player.usage > 2 * ranked[1].player.usage + 0.1:
                chosen.append(ranked[0])
        return tuple(chosen)

    def _near(self, words: list[str], cutoff: float) -> Optional[tuple[str, ...]]:
        """Closest surname to misheard words such as "La Porta" or "Gibs"."""
        joined = "".join(words)
        if len(joined) < 4:
            return None
        scored = [
            (similar(joined, "".join(name)), name)
            for name in self.by_surname
            if abs(len("".join(name)) - len(joined)) < 3 and name[0][0] == joined[0]
        ]
        score, name = max(scored, default=(0, None))
        return name if score >= cutoff else None

    def find(self, text: str) -> list[Mention]:
        found = list(re.finditer(r"[A-Za-z][A-Za-z'’.\-]*", text))
        words = [letters(re.sub(r"['’]s$", "", m[0])) for m in found]
        words = ["st" if w == "saint" else w for w in words]
        cased = text not in (text.lower(), text.upper())

        def capital(i):
            return not cased or found[i][0][0].isupper()

        mentions, i = [], 0
        while i < len(found):
            hit = None
            for size in range(min(self.longest, len(found) - i), 0, -1):
                name = tuple(words[i : i + size])
                if name in self.by_surname and capital(i + size - 1):
                    hit = (size, name)
                    break
            if hit is None and capital(i):
                for size in (2, 1):
                    if i + size <= len(found) and capital(i + size - 1):
                        name = self._near(words[i : i + size], 0.82 if cased else 0.99)
                        if name:
                            hit = (size, name)
                            break
            if hit is None:
                i += 1
                continue
            size, name = hit
            players = self._choose(self.by_surname[name], words[i - 1] if i else "")
            if players:
                begin = i - 1 if i and words[i - 1] in {p.first for p in players} else i
                mentions.append(Mention(found[begin].start(), found[i + size - 1].end(), players))
            i += size
        return mentions


def hear(text: str, names: NameFinder, offense: Optional[str]) -> Heard:
    """Pull cues, injuries, who-is-on-whom and coverage out of one sentence."""
    low, heard = text.lower(), Heard()
    for pattern, values in CUE_PHRASES:
        if re.search(pattern, low):
            heard.cues.update(values)
    box = re.search(BOX, low)
    if box:
        word = box[1] or box[2]
        heard.cues["box"] = NUMBERS.get(word) or int(word)
    heard.coverage = "man" if re.search(MAN, low) else "zone" if re.search(ZONE, low) else None

    mentions = names.find(text)
    if re.search(HURT, low) and not re.search(NOT_HURT, low):
        for m in mentions:
            stop = re.search(r"[.!?](\s|$)", text[m.end :])
            rest = low[m.end :][: stop.start() if stop else None]
            if len(m.players) == 1 and re.search(HURT, rest):
                heard.injuries.append((m.players[0].team, m.players[0].player.name))
    if offense:
        for a, b in zip(mentions, mentions[1:]):
            pair = _pair(text[a.end : b.start], a, b, offense)
            if pair:
                heard.pairs.append(pair)
    return heard


CALL_PHRASES = [  # first match wins
    ("Punt", r"\bpunts?\b|\bpunted\b"),
    ("Field goal", r"\bfield goal\b.*\b(good|no good|wide|blocked)\b"),
    (
        "Pass",
        r"\b(throws?|threw|passes|sacked|scrambles?|intercepted|picked off|incomplete)\b"
        r"|\b(complete|caught|pass) (to|by|for|intended)\b|\bpass is\b|\bmakes the catch\b",
    ),
    ("Outside run", r"\b(toss|sweep|pitch|bounces (it )?outside|off (left|right) tackle)\b"),
    (
        "Inside run",
        r"\bup the middle\b|\b(hands off|handoff|hand-off|carries|carry|rushes for|runs for)\b",
    ),
]


def call_heard(text: str) -> Optional[str]:
    """The kind of play the announcer just described, or None."""
    low = text.lower()
    return next((call for call, phrase in CALL_PHRASES if re.search(phrase, low)), None)


def _pair(between: str, a: Mention, b: Mention, offense: str) -> Optional[tuple[str, str]]:
    if re.search(r"[.!?;]\s", between):
        return None
    words = re.sub(r"\s+", " ", re.sub(r"[^a-z' \-]", " ", between.lower())).strip()
    words = re.sub(r"^'s ", "is ", words)
    if not LINK.match(words):
        return None
    catchers, cover = ("rec", "rb"), ("db", "lb")
    receiver, defender = b.on(offense, catchers), a.on(offense, cover, same=False)
    if receiver and defender:
        return receiver, defender
    receiver, defender = a.on(offense, catchers), b.on(offense, cover, same=False)
    if receiver and defender and words != "on":
        return receiver, defender
    return None


def speech_ready() -> bool:
    return (SPEECH_FOLDER / SPEECH_MODEL).is_dir() and (SPEECH_FOLDER / "silero_vad.onnx").is_file()


def download_speech_model() -> None:
    SPEECH_FOLDER.mkdir(exist_ok=True)

    def fetch(name: str) -> Path:
        path, last = SPEECH_FOLDER / name, [-1]

        def progress(blocks, size, total):
            tenth = min(10, blocks * size * 10 // max(total, 1))
            if tenth != last[0]:
                last[0] = tenth
                print(f"\r{name}: {tenth * 10}%", end="", flush=True)

        urllib.request.urlretrieve(RELEASES + name, path, progress)
        print()
        return path

    fetch("silero_vad.onnx")
    archive = fetch(SPEECH_MODEL + ".tar.bz2")
    with tarfile.open(archive) as bundle:
        bundle.extractall(SPEECH_FOLDER, filter="data")
    os.remove(archive)
    print("Speech model ready.")


class SpeechListener:
    """Feed it 16 kHz mono 16-bit samples. It calls on_text for each stretch of speech."""

    def __init__(self, on_text: Callable[[str], None], threads: int = 3):
        import numpy as np
        import sherpa_onnx

        self._np = np
        model = SPEECH_FOLDER / SPEECH_MODEL
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(model / "encoder.int8.onnx"),
            decoder=str(model / "decoder.int8.onnx"),
            joiner=str(model / "joiner.int8.onnx"),
            tokens=str(model / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=threads,
        )
        config = sherpa_onnx.VadModelConfig()
        config.sample_rate = SAMPLE_RATE
        config.silero_vad.model = str(SPEECH_FOLDER / "silero_vad.onnx")
        config.silero_vad.threshold = 0.4
        config.silero_vad.min_silence_duration = 0.35
        config.silero_vad.min_speech_duration = 0.4
        config.silero_vad.max_speech_duration = 9
        self._window = config.silero_vad.window_size
        self._detector = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
        self._queue: queue.Queue = queue.Queue(200)
        self._on_text = on_text
        self.error = ""
        self.idle = True  # nothing waiting to be heard
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, samples: Optional[bytes]) -> None:
        """None means the sound has ended, so finish the last sentence."""
        try:
            self._queue.put_nowait(samples)
        except queue.Full:
            pass  # behind real time: dropping sound beats falling further behind

    def _run(self) -> None:
        np = self._np
        waiting = np.zeros(0, np.float32)
        while True:
            samples = self._queue.get()
            self.idle = False
            try:
                if samples is None:
                    self._detector.flush()
                else:
                    new = np.frombuffer(samples, np.int16).astype(np.float32) / 32768
                    waiting = np.r_[waiting, new]
                    while len(waiting) >= self._window:
                        self._detector.accept_waveform(waiting[: self._window])
                        waiting = waiting[self._window :]
                while not self._detector.empty():
                    speech = self._detector.front.samples
                    self._detector.pop()
                    stream = self._recognizer.create_stream()
                    stream.accept_waveform(SAMPLE_RATE, speech)
                    self._recognizer.decode_stream(stream)
                    if text := stream.result.text.strip():
                        self._on_text(text)
            except Exception as error:  # keep listening whatever one sentence does
                self.error = f"{type(error).__name__}: {error}"
            self.idle = self._queue.empty()
