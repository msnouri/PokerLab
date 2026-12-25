"""Validated boundary between editable/screen-derived data and the policy."""
from dataclasses import asdict
import math
import random
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "poker_lab"
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from pokerlab import __version__ as POKERLAB_VERSION
from pokerlab.agent import Agent, Observation, CARD_TEXT, equity
from pokerlab.strategies import selectable_strategies

STRATEGIES = {s.id: s for s in selectable_strategies()}


def cards(text):
    """Accept As Kh, As,Kh, or AsKh; reject unknown and repeated cards."""
    value = "".join(text.replace(",", " ").replace("10", "T").split())
    if len(value) % 2:
        raise ValueError("Cards use rank + suit, for example As Kh or 10h 9h.")
    result = tuple(value[i].upper() + value[i + 1].lower() for i in range(0, len(value), 2))
    if any(c not in CARD_TEXT for c in result):
        raise ValueError("Use ranks 2–9,T,J,Q,K,A and suits c,d,h,s.")
    if len(set(result)) != len(result):
        raise ValueError("A card appears more than once.")
    return result


def validate(data):
    """No policy call until cards, integer chip units, and bounds are valid."""
    data = dict(data)
    for key in ("hole", "board"):
        data[key] = cards(data[key]) if isinstance(data[key], str) else tuple(data[key])
    if len(data["hole"]) != 2 or len(data["board"]) not in (0, 3, 4, 5):
        raise ValueError("Enter two hole cards and 0, 3, 4, or 5 board cards.")
    known = data["hole"] + data["board"]
    if any(c not in CARD_TEXT for c in known) or len(set(known)) != len(known):
        raise ValueError("Cards must be valid and unique across your hand and board.")
    for key in ("seat", "players", "active", "stack", "big_blind", "pot", "to_call", "bet", "street_raises", "remaining"):
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key.replace('_', ' ')} must be a non-negative integer.")
    if not 2 <= data["players"] <= 8 or not 2 <= data["active"] <= data["players"]:
        raise ValueError("Use 2–8 seats, with at least two active players.")
    if not 0 <= data["seat"] < data["players"] or not data["players"] <= data["remaining"] <= 10000:
        raise ValueError("Seat or tournament player count is inconsistent.")
    if data["big_blind"] <= 0 or data["stack"] <= 0:
        raise ValueError("Big blind and remaining stack must be positive.")
    if data["to_call"] > data["stack"]:
        raise ValueError("Call cost must be capped at your remaining stack.")
    if data["pot"] < data["bet"] + data["to_call"]:
        raise ValueError("Pot must include the bets already on the table, including the bet you face.")
    for key in ("position", "opponent_looseness", "opponent_aggression"):
        value = data[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key.replace('_', ' ')} must be between 0 and 1.")
    for key in ("preflop_raiser", "checked_before", "tournament"):
        if not isinstance(data[key], bool):
            raise ValueError(f"{key.replace('_', ' ')} must be true or false.")
    if data.get('heads_up_in_position') is not None and type(data['heads_up_in_position']) is not bool:
        raise ValueError('Heads-up position must be a boolean or unknown')
    normalize_context(data)
    lo, hi = data["min_raise_to"], data["max_raise_to"]
    if (lo is None) != (hi is None):
        raise ValueError("Both raise bounds must be supplied, or both left unavailable.")
    if lo is not None:
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (lo, hi)):
            raise ValueError("Raise bounds must be integer chip amounts.")
        if not data["bet"] + data["to_call"] < lo <= hi <= data["bet"] + data["stack"]:
            raise ValueError("Raise-to bounds conflict with your current bet, call cost, or stack.")
    return Observation(**data)


ACTIONS = ("fold", "check", "call", "raise", "allin")


def normalize_context(data):
    """Check the optional public context (history, stacks, bets, payouts) in place."""
    players = data["players"]
    if not isinstance(data.get('hand_id',''),str) or len(data.get('hand_id',''))>160:
        raise ValueError('Hand identifier must be an opaque public label of at most 160 characters.')
    history = []
    for record in data.get("history", ()) or ():
        record = tuple(record)
        if len(record) != 9:
            raise ValueError("Each history entry needs nine fields.")
        seat, street, action, amount, to_call, pot, raises, stack, active = record
        numbers = (seat, street, amount, to_call, pot, raises, stack, active)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in numbers):
            raise ValueError("History numbers must be non-negative integers.")
        if seat >= players or street > 3 or action not in ACTIONS:
            raise ValueError("History entry has an unknown seat, street or action.")
        history.append(record)
    data["history"] = tuple(history)
    for key in ("stacks", "bets"):
        values = tuple(data.get(key, ()) or ())
        if values and (len(values) != players or any(isinstance(v, bool) or not isinstance(v, int) or v < 0
                                                     for v in values)):
            raise ValueError(f"{key} must list a non-negative chip count for every seat.")
        data[key] = values
    payouts = tuple(data.get("payouts", ()) or ())
    if payouts and (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in payouts)
                    or sum(payouts) > 1 + 1e-9):
        raise ValueError("Payouts must be prize shares between 0 and 1 that sum to at most 1.")
    data["payouts"] = tuple(float(v) for v in payouts)
    reads = tuple(tuple(r) for r in data.get("reads", ()) or ())
    if reads and (len(reads) != players or any(len(r) not in (0, 14) or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in r) for r in reads)):
        raise ValueError("Reads must hold 14 non-negative counts, or none, for every seat.")
    data["reads"] = reads
    return data


class Advisor:
    def __init__(self, registry=None):
        self.agents = {}
        self.rng = random.Random()
        self.registry = STRATEGIES if registry is None else registry

    def recommend(self, data, strategy="S55"):
        start = time.perf_counter()
        obs = validate(data)
        if strategy not in self.registry:
            raise ValueError("Unknown strategy.")
        if strategy not in self.agents:
            self.agents[strategy] = Agent(self.registry[strategy])
        agent = self.agents[strategy]
        action, amount = agent.decide(obs, self.rng.random())
        if action == "call":
            action = "call" if obs.to_call else "check"
        return {"action": action, "raise_to": amount if action == "raise" else None,
                "call_cost": obs.to_call, "equity": equity(tuple(sorted(obs.hole)), obs.board, obs.active - 1),
                "pot_odds": obs.to_call / (obs.pot + obs.to_call) if obs.to_call else 0,
                "policy_ms": (time.perf_counter() - start) * 1000, "strategy": strategy,
                "policy_details":dict(agent.last_details)}


def example():
    return asdict(Observation(("As", "Qs"), ("Js", "Ts", "2d"), 5, 6, 3, 1800, 20,
                              300, 100, 0, 200, 1800, 1., 1, True, False, remaining=6))
