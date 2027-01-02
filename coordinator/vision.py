"""Reads formations, jersey numbers and finished plays from video frames with Claude.

Needs your own Claude API sign-in. Every reading is billed to it.
"""

from __future__ import annotations

import base64
from typing import List, Literal, Optional

import anthropic
from pydantic import BaseModel

MODELS = {  # name, then dollars per token in and out
    "claude": ("claude-opus-5-6", 4e-6, 20e-6),
    "haiku": ("claude-haiku-5-5", 0.1e-6, 0.5e-6),
}

BEFORE_SNAP = """This is one frame of football video, usually an NFL broadcast.
A detector drew thin boxes with small numbers on the people it found. Those numbers are box
ids, not jersey numbers. Ignore any prediction panel drawn over the video.
Report only what you can see. Use null for anything you cannot read with confidence, and never
fill in a jersey number from who usually plays.

- view: "presnap" only if both teams are lined up before a snap in a game camera angle.
- offense, defense: standard team abbreviations such as DET or NYG, from the score graphic and
  uniforms. scores, quarter, clock (as M:SS), down and distance: from the score graphic.
  For goal to go, distance is null and goal_to_go is true.
- yards_to_goal: yards from the ball to the end zone the offense is attacking, 1 to 99, from the
  graphic or the painted yard numbers.
- quarterback: shotgun, pistol, under_center or unclear.
- backs: running backs behind or beside the quarterback.
- box: defenders within about five yards of the line and near the tackles.
- players: for each drawn box on a player, the box id, whether that player is on offense or
  defense, and the jersey number if readable. Leave out officials, coaches and fans.
- pairs: for each receiver, tight end or back lined up as a receiver, the box id of that player
  and the box id of the defender lined up across from them.
- coverage: man or zone only if the alignment shows it clearly. Otherwise unclear."""

AFTER_PLAY = """These frames are from one football play, in order, starting at the snap.
{context}
Say what was run, using only what the frames show. Use unclear or null rather than guessing.

- call: the closest of the listed calls. Draws count as inside runs.
- concept: the run scheme or pass concept in a few words, for example "outside zone left" or
  "mesh", or null.
- coverage: man, zone or unclear, judged by how defenders move with receivers.
- result: what happened to the ball. Use unknown if the ending is not shown.
- yards: yards gained, negative for a loss, or null if you cannot tell.
- summary: one plain sentence on what happened, under 20 words."""


class SeenPlayer(BaseModel):
    box: int
    side: Literal["offense", "defense"]
    jersey: Optional[int]


class SeenPair(BaseModel):
    receiver_box: int
    defender_box: int


class FormationReading(BaseModel):
    view: Literal["presnap", "other"]
    offense: Optional[str]
    defense: Optional[str]
    offense_score: Optional[int]
    defense_score: Optional[int]
    quarter: Optional[int]
    clock: Optional[str]
    down: Optional[int]
    distance: Optional[int]
    goal_to_go: bool
    yards_to_goal: Optional[int]
    quarterback: Literal["shotgun", "pistol", "under_center", "unclear"]
    backs: Optional[int]
    box: Optional[int]
    players: List[SeenPlayer]
    pairs: List[SeenPair]
    coverage: Literal["man", "zone", "unclear"]

    def cues(self) -> dict[str, float]:
        """Model inputs, leaving out counts that can't be right."""
        out: dict[str, float] = {}
        if self.quarterback != "unclear":
            under = self.quarterback == "under_center"
            out.update(shotgun=int(not under), under=int(under))
        if self.backs is not None and 0 <= self.backs <= 3:
            out["bf"] = self.backs
        if self.box is not None and 3 <= self.box <= 11:
            out["box"] = self.box
        return out


class PlayReading(BaseModel):
    call: Literal[
        "Inside run",
        "Outside run",
        "Screen",
        "Play-action pass",
        "Dropback pass",
        "Field goal",
        "Punt",
        "unclear",
    ]
    concept: Optional[str]
    coverage: Literal["man", "zone", "unclear"]
    result: Literal[
        "complete",
        "incomplete",
        "intercepted",
        "sack",
        "scramble",
        "run",
        "fumble_lost",
        "touchdown",
        "kick",
        "unknown",
    ]
    yards: Optional[int]
    summary: str


class ReadingFailed(Exception):
    """The message is safe to show on screen."""


class FrameReader:
    def __init__(self, choice: str = "claude"):
        self.model, self._input_price, self._output_price = MODELS[choice]
        self._client = anthropic.Anthropic(timeout=40, max_retries=1)
        self.dollars = 0.0

    def before_snap(self, jpeg: bytes) -> FormationReading:
        return self._ask([jpeg], BEFORE_SNAP, FormationReading)

    def after_play(self, jpegs: list[bytes], context: str) -> PlayReading:
        return self._ask(jpegs, AFTER_PLAY.format(context=context), PlayReading)

    def _ask(self, jpegs: list[bytes], prompt: str, shape: type[BaseModel]):
        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.standard_b64encode(jpeg).decode(),
                },
            }
            for jpeg in jpegs
        ]
        content.append({"type": "text", "text": prompt})
        # If Opus declines a frame, the API retries it on another Claude model. Haiku has no
        # such retry, so a declined frame is skipped.
        retry = {}
        if self.model.startswith("claude-opus"):
            retry = dict(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        try:
            reply = self._client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                **retry,
                output_config={"effort": "low"},
                output_format=shape,
                messages=[{"role": "user", "content": content}],
            )
        except anthropic.AuthenticationError as error:
            raise ReadingFailed("Claude API sign-in was refused") from error
        except anthropic.APIStatusError as error:
            raise ReadingFailed(f"Claude API error {error.status_code}") from error
        except anthropic.APIConnectionError as error:
            raise ReadingFailed("Could not reach the Claude API") from error
        except (ValueError, TypeError, anthropic.AnthropicError) as error:
            missing = "auth" in str(error).lower() or "api_key" in str(error).lower()
            text = "No Claude API sign-in found" if missing else "The reading came back incomplete"
            raise ReadingFailed(text) from error
        usage = reply.usage
        self.dollars += (
            usage.input_tokens * self._input_price + usage.output_tokens * self._output_price
        )
        if reply.stop_reason != "end_turn" or reply.parsed_output is None:
            raise ReadingFailed(f"No reading for that frame ({reply.stop_reason})")
        return reply.parsed_output
