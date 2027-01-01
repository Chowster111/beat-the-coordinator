"""What the overlay says about a player: two lines at a glance, everything when opened."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .brain import Brain, plain
from .game import Game
from .models import Player

MPH = 2.045  # yards a second to miles an hour
SEASONS = Path(__file__).parent / "data" / "seasons.json"


@dataclass
class Card:
    title: str
    brief: list[str] = field(default_factory=list)  # shown when pointing at the player
    sections: list[tuple[str, list[str]]] = field(default_factory=list)  # shown when opened
    alert: str = ""  # an injury worth knowing about


@dataclass
class Moment:
    """What the picture says about one player right now."""

    speed: Optional[float] = None  # yards a second
    route: str = ""
    route_chance: float = 0.0
    others: list[tuple[str, float]] = field(default_factory=list)  # the next likeliest
    target: Optional[float] = None  # chance of getting the ball
    across: str = ""  # the opponent probably matched up with them
    nearest: str = ""  # the closest opponent, when their name is known
    space: Optional[float] = None  # yards to the closest opponent


class CardMaker:
    def __init__(self, brain: Brain, path: Path = SEASONS):
        saved = json.loads(path.read_text())
        self._brain, self._through, self._seasons = brain, saved["through"], saved["players"]

    def make(self, team: str, player: Player, game: Optional[Game], now: Moment) -> Card:
        season = self._seasons.get(team, {}).get(player.name, {})
        tonight = game.tonight.get(plain(player.name), []) if game else []
        first = {"qb": "INT", "rb": "carr", "rec": "caught"}.get(player.group, "tackles")
        tonight = sorted(tonight, key=lambda line: first not in line)  # their main job first
        health = game.health.get(plain(player.name), "") if game else ""
        card = Card(f"{player.name}, {player.position}, {team} #{player.number}", alert=health)

        play = self._this_play(player, now)
        if tonight:
            card.brief.append("Today: " + tonight[0])
        elif season:
            card.brief.append("Season: " + season["season"][0])
        if play:
            card.brief.append(play[0])

        opponent = self._opponent(team, player, game, now.across)
        for heading, lines in (
            ("This play", play),
            ("Matchup", opponent),
            ("Today", tonight),
            (f"Season, through week {self._through}", self._season(season)),
            ("Role", self._role(team, player)),
        ):
            if lines:
                card.sections.append((heading, lines))
        if season:
            when, *did = season["last"]
            card.sections.append((when, did))
        return card

    @staticmethod
    def _this_play(player: Player, now: Moment) -> list[str]:
        lines = []
        if now.target is not None and now.target >= 0.05:
            what = "to run it" if now.route == "run" else "to get the ball"
            lines.append(f"{now.target:.0%} {what}")
        if now.route and now.route != "run":
            others = " or ".join(f"{name} ({chance:.0%})" for name, chance in now.others[:2])
            lines.append(f"Looks like a {now.route} ({now.route_chance:.0%})")
            if others and now.route_chance < 0.6:
                lines.append(f"Could be a {others}")
        if now.space is not None:
            lines.append(
                f"About {now.space:.0f} yards from {now.nearest or 'the nearest opponent'}"
            )
        if now.speed is not None and now.speed > 1:
            lines.append(f"Moving {now.speed * MPH:.0f} mph")
        return lines

    def _opponent(self, team: str, player: Player, game: Optional[Game], across: str) -> list[str]:
        """Who guards a receiver or whom a defender guards. across is a guess from the picture,
        used until somebody says it."""
        if not game or team not in game.teams:
            return []
        rosters = self._brain.rosters
        other, lines = game.other(team), []
        for receiver, (defender, how) in game.guards[team].items():
            if receiver == player.name and how != "assumed":
                lines.append(f"Guarded by {defender}")
                guard = next((p for p in rosters.get(other, []) if p.name == defender), None)
                lines += self._allows(guard)
        for receiver, (defender, how) in game.guards[other].items():
            if defender == player.name and how != "assumed":
                lines.append(f"Guarding {receiver}")
                lines += self._seasons.get(other, {}).get(receiver, {}).get("season", [])[:1]
        other_player = next((p for p in rosters.get(other, []) if p.name == across), None)
        if not lines and other_player:
            if player.group in ("dl", "lb", "db"):
                lines.append(f"Probably on {across}")
                lines += self._seasons.get(other, {}).get(across, {}).get("season", [])[:1]
            else:
                lines += [f"Probably guarded by {across}", *self._allows(other_player)]
        return lines

    @staticmethod
    def _allows(player: Optional[Player]) -> list[str]:
        if not player or not player.coverage or not player.coverage.get("n"):
            return []
        return [f"Allows {player.coverage['a']} yards a target ({player.coverage['n']} targets)"]

    @staticmethod
    def _season(season: dict) -> list[str]:
        if not season:
            return []
        lines = [f"{season['games']} games", *season["season"]]
        if "form" in season and season["games"] > 5:
            lately, usual = season["form"]
            lines.append(f"{lately} yards a game over the last 4, {usual} all season")
        return lines

    def _role(self, team: str, player: Player) -> list[str]:
        lines = [f"On the field for {player.usage:.0%} of recent snaps"]
        usage = self._brain.usage.get(team, {})
        for kind, share, good in (("rec", "targets", "caught"), ("run", "carries", "successful")):
            rows = usage.get(kind, [])
            total = sum(row[2] for row in rows if row[5]) or 1
            for row in rows:
                if row[0] == player.name:
                    lines.append(f"{row[2] / total:.0%} of recent team {share}, {row[4]}% {good}")
        if player.group == "qb" and player.name in self._brain.quarterbacks:
            worth = self._brain.quarterbacks[player.name]
            lines.append(f"{worth:+.2f} expected points per dropback")
        if player.routes:
            best = sorted(zip(player.routes, self._brain.routes), reverse=True)[:3]
            lines.append("Runs most: " + ", ".join(f"{n.lower()} {p:.0%}" for p, n in best))
        return lines + self._allows(player)
