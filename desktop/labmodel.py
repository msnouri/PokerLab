"""Agent Lab logic with no Qt in it: tables, tournaments, coach, ranges, grading.

Everything the window shows is computed here so it can be tested headless.
Opponent cards stay inside `LabTable`; a view exposes them only after a hand
that ended in a showdown, and only for the players who reached it.
"""
from collections import Counter, deque
from dataclasses import asdict, replace
import random
import uuid
import time

import numpy as np
from pokerkit import Automation, Card, NoLimitTexasHoldem

from .model import Agent, Observation, STRATEGIES, CARD_TEXT, Advisor, validate
from pokerlab.agent import equity, hand_key, draw_strength, board_wetness
from pokerlab.custom import load_custom
from pokerlab.library.positions import position_name
from pokerlab.ranges import class_name, class_weights, equity_vs, hero_equity, range_width, ranges_for, _seed
from pokerlab.tournament import LEVELS, SPEEDS, Structure, call_check, icm
from pokerlab.library.learned import preflop_choices, preflop_mix, share_of, usable
from pokerlab.valuenet.features import READS

RANKS = "AKQJT98765432"
STREETS = ("Preflop", "Flop", "Turn", "River")
DEPTHS = (12, 25, 50, 100, 200)
TABLE_SIZES = {6: "6-max", 5: "5-handed", 4: "4-handed", 3: "3-handed", 2: "Heads-up"}
FORMATS = ("cash", "sng")
SPEED_NAMES = {"regular": "Regular", "turbo": "Turbo", "hyper": "Hyper"}
DEFAULT_LINEUP = ("S08", "S18", "S23", "S33", "S53")
RANDOM = "random"
# Opponent presets: five policy ids each (smaller tables use the first ones). Families are
# described in poker_lab/pokerlab/strategies.py.
PRESETS = {
    "Mixed table": DEFAULT_LINEUP,
    "All random": (RANDOM,) * 5,
    "Tight and careful": ("S03", "S08", "S38", "S68", "S53"),
    "Loose and aggressive": ("S18", "S20", "S58", "S15", "S43"),
    "Callers and bluff-catchers": ("S23", "S28", "S33", "S38", "S48"),
    "Five copies of S55": ("S55",) * 5,
    "Five copies of T10, the hardest table": ("T10",) * 5,
}
NAMES = ("Atlas", "Cedar", "Orion", "Aspen", "Nova", "River", "Juno", "Sage", "Reed", "Wren", "Lark", "Onyx")
BB = 20
MATRIX_DRAWS = (.1, .3, .5, .7, .9)

# Built-in policies plus the ones saved from the strategy editor.
REGISTRY = dict(STRATEGIES)


def refresh_custom(directory=None):
    """Reload custom strategies from disk into REGISTRY; returns their ids."""
    for sid in [k for k in REGISTRY if k.startswith("U")]:
        del REGISTRY[sid]
    custom = load_custom(directory)
    REGISTRY.update({s.id: s for s in custom})
    return [s.id for s in custom]


refresh_custom()
RANDOM_POOL = tuple(sorted(k for k in STRATEGIES if k[0] in "ST"))


def strategy_title(sid):
    s = REGISTRY[sid]
    return f"{sid} · {s.label}"


def ordered_ids():
    return sorted(REGISTRY, key=lambda k: ("STRU".index(k[0]), k))


def exploits(sid):
    """True for T11, whose values count on weak opponents, False for T10, None for policies without values."""
    return {"ValueNetwork": False, "SoftTableNetwork": True}.get(REGISTRY[sid].policy)


def is_slow(sid):
    """Policies whose decisions need range estimates; their grids fill in row by row."""
    s = REGISTRY[sid]
    return bool(s.ranges or s.policy in ("RangeAwareS55", "IcmJamFold", "TunedRangeAware", "SLMERanges"))


def hud_numbers(c):
    """Opponent statistics in percent from raw counts (None until the first chance)."""
    def pct(made, chances):
        return round(100 * c[made] / c[chances]) if c[chances] else None
    return {"hands": c["hands"], "vpip": pct("vpip", "hands"), "pfr": pct("pfr", "hands"),
            "three_bet": pct("three", "three_opp"), "fold_to_three": pct("fold3", "fold3_opp"),
            "cbet": pct("cbet", "cbet_opp"), "fold_to_bet": pct("fold_bet", "fold_bet_opp"),
            "wtsd": pct("wtsd", "saw_flop"), "won_at_showdown": pct("wsd", "wtsd"),
            "aggression": round(c["post_aggr"] / c["post_call"], 1) if c["post_call"] else
            (float(c["post_aggr"]) if c["post_aggr"] else None)}


class LabTable:
    """A table of fixed players with a moving button.

    Player 0 is the hero; players 1.. sit clockwise from them and keep their
    chair, name and policy for the whole session. `opponents` holds one policy
    id per opponent, or RANDOM to draw one from RANDOM_POOL when the table opens.

    Cash (`fmt='cash'`): with `carry=True` stacks carry over and a busted player
    rebuys to `depth_bb`; with `carry=False` everyone restarts each hand.
    Sit and go (`fmt='sng'`): everyone starts with the same chips, blinds rise
    every few hands, busted players leave their chair, and the hero's session
    ends when they bust or win.
    """

    def __init__(self, seed=None, players=6, depth_bb=100, opponents=None, carry=True, fmt="cash", speed="turbo"):
        if players not in TABLE_SIZES:
            raise ValueError("The lab table seats two to six players.")
        if fmt not in FORMATS:
            raise ValueError("Format must be a cash game or a sit and go.")
        if fmt == "cash" and depth_bb not in DEPTHS:
            raise ValueError(f"Stack depth must be one of {DEPTHS} big blinds.")
        spec = list(opponents) if opponents is not None else list(DEFAULT_LINEUP[:players - 1])
        if len(spec) != players - 1:
            raise ValueError(f"Choose {players - 1} opponents.")
        if any(s != RANDOM and s not in REGISTRY for s in spec):
            raise ValueError("Unknown opponent strategy.")
        self.rng = random.Random(seed)
        self.players, self.carry, self.format = players, carry, fmt
        self.structure = Structure(players, speed) if fmt == "sng" else None
        self.speed = speed
        self.bb = self.structure.blinds(1)[1] if self.structure else BB
        self.depth_bb = self.structure.start // self.bb if self.structure else depth_bb
        self.spec = tuple(spec)
        self.lineup = tuple(self.rng.choice(RANDOM_POOL) if s == RANDOM else s for s in spec)
        names = list(NAMES)
        self.rng.shuffle(names)
        self.names = ["You"] + names[:players - 1]
        self.bots = [None] + [Agent(REGISTRY[s]) for s in self.lineup]
        start = self.structure.start if self.structure else depth_bb * BB
        self.stacks = [start] * players
        self.seated = list(range(players))
        self.places = {}
        self.button = self.rng.randrange(players)
        self.public_session_id = uuid.uuid4().hex
        self.hand_no = 0
        self.rebuys = 0
        self.over = False
        self.results = []          # hero net in big blinds, one entry per finished hand
        self.hud = {p: Counter() for p in range(players)}
        self.new_hand()

    # ----- seats ----------------------------------------------------------
    @property
    def n(self):
        """Players dealt into the current hand."""
        return len(self.seats)

    def seat_of(self, player):
        """Engine seat of a player this hand (0 small blind, 1 big blind, last the button;
        heads-up seat 1 is the button), or None if they are not in the hand."""
        return self.seats.index(player) if player in self.seats else None

    def player_at(self, seat):
        return self.seats[seat]

    @property
    def hero(self):
        return self.seat_of(0)

    def _move_button(self):
        for step in range(1, self.players + 1):
            candidate = (self.button + step) % self.players
            if candidate in self.seated:
                self.button = candidate
                return

    # ----- dealing and engine bookkeeping -------------------------------
    def new_hand(self):
        if self.hand_no and self.state.status:
            raise ValueError("Finish the current hand first.")
        if self.over:
            raise ValueError("The tournament is over. Start a new one.")
        if self.hand_no:
            self._move_button()
        self.hand_no += 1
        for bot in self.bots:
            if bot is not None:
                bot.start_hand()
        self.notes = []
        if self.structure:
            sb, self.bb = self.structure.blinds(self.hand_no)
            if self.hand_no > 1 and self.structure.blinds(self.hand_no - 1)[1] != self.bb:
                self.notes.append(f"Blinds up to {sb}/{self.bb}")
        else:
            full = self.depth_bb * self.bb
            for player in range(self.players):
                if not self.carry:
                    self.stacks[player] = full
                elif self.stacks[player] < self.bb:
                    self.stacks[player] = full
                    self.rebuys += player == 0
                    self.notes.append(f"{self.names[player]} rebuy{'' if player == 0 else 's'} for {self.depth_bb} bb")
        k = self.seated.index(self.button)
        n = len(self.seated)
        self.seats = [self.seated[(seat + k + 1) % n] for seat in range(n)]
        self.street, self.raises, self.raiser = -1, 0, None
        self.checked = set()
        self.history = []
        self.public = []
        self.last_action = {}
        self.recorded = False
        self.start = [self.stacks[self.player_at(seat)] for seat in range(n)]
        auto = tuple(a for a in Automation if a != Automation.HOLE_DEALING)
        self.state = NoLimitTexasHoldem.create_state(
            auto, True, 0, (self.bb // 2, self.bb), self.bb, list(self.start), n)
        deck = list(CARD_TEXT)
        self.rng.shuffle(deck)
        self.state.deck_cards = deque(next(Card.parse(c)) for c in deck)
        for i in range(n):
            self.state.deal_hole(2, i)
        self._holes = [tuple(repr(c) for c in self.state.hole_cards[i]) for i in range(n)]
        self._advance()

    @property
    def board(self):
        return tuple(repr(c) for row in self.state.board_cards for c in row)

    def payouts(self):
        return self.structure.payouts if self.structure else ()

    def _sync_street(self):
        if self.state.street_index is not None and self.state.street_index != self.street:
            self.street = self.state.street_index
            self.raises = 0
            self.checked = set()

    def observation(self, seat=None):
        self._sync_street()
        i = self.hero if seat is None else seat
        s = self.state
        if not s.status or s.actor_index != i:
            raise ValueError("There is no decision for this player.")
        can_raise = s.can_complete_bet_or_raise_to()
        live = sum(s.statuses)
        in_position = None
        if live == 2:
            in_position = i > next(j for j in range(self.n) if j != i and s.statuses[j])
        return Observation(
            self._holes[i], self.board, i, self.n, live, s.stacks[i], self.bb,
            s.total_pot_amount, s.checking_or_calling_amount, s.bets[i],
            s.min_completion_betting_or_raising_to_amount if can_raise else None,
            s.max_completion_betting_or_raising_to_amount if can_raise else None,
            i / (self.n - 1), self.raises, self.raiser == i, i in self.checked,
            tournament=self.structure is not None, remaining=self.n, heads_up_in_position=in_position,
            history=tuple(self.public), stacks=tuple(s.stacks), bets=tuple(s.bets),
            hand_id=f'lab-{self.public_session_id}-{self.hand_no}',
            reads=tuple(tuple(self.hud[self.player_at(k)][name] for name in READS) for k in range(self.n)),
            payouts=self.payouts()[:self.n])

    def _act(self, i, action, amount=0):
        self._sync_street()
        s = self.state
        street = self.street
        to_call, pot, stack, active = s.checking_or_calling_amount, s.total_pot_amount, s.stacks[i], sum(s.statuses)
        raises_before = self.raises
        if action == "raise":
            if not s.can_complete_bet_or_raise_to(amount):
                raise ValueError("That raise is outside the legal raise-to bounds.")
            verb = "raises to" if s.checking_or_calling_amount or (street == 0) else "bets"
            all_in = amount == s.max_completion_betting_or_raising_to_amount
            s.complete_bet_or_raise_to(amount)
            self.raises += 1
            if street == 0:
                self.raiser = i
            label = f"{verb} {self.in_bb(amount)}" + (" (all-in)" if all_in else "")
            short = "All-in " + self.in_bb(amount) if all_in else ("Raise " if verb != "bets" else "Bet ") + self.in_bb(amount)
            kind, paid = ("allin" if all_in else "raise"), amount
        elif action == "fold":
            if not s.can_fold():
                raise ValueError("Folding is unavailable; check instead.")
            s.fold()
            label, short = "folds", "Fold"
            kind, paid = "fold", 0
        elif action in ("call", "check"):
            cost = s.checking_or_calling_amount
            s.check_or_call()
            if not cost:
                self.checked.add(i)
            label = f"calls {self.in_bb(cost)}" if cost else "checks"
            short = f"Call {self.in_bb(cost)}" if cost else "Check"
            kind, paid = ("call" if cost else "check"), cost
        else:
            raise ValueError("Unknown action.")
        self.public.append((i, street, kind, paid, to_call, pot, raises_before, stack, active))
        self.last_action[i] = {"text": short, "kind": action if action != "check" else "call", "street": street}
        self.history.append({"seat": i, "hero": i == self.hero, "street": street,
                             "who": self.names[self.player_at(i)], "text": label})

    def in_bb(self, chips):
        value = chips / self.bb
        return f"{value:.0f} bb" if value == int(value) else f"{value:.1f} bb"

    def _advance(self):
        for _ in range(400):
            s = self.state
            if not s.status:
                self._record()
                return
            if s.actor_index == self.hero:
                return
            i = s.actor_index
            if i is None:
                raise RuntimeError("The engine has an unresolved action.")
            action, amount = self.bots[self.player_at(i)].decide(self.observation(i), self.rng.random())
            self._act(i, action, amount)
        raise RuntimeError("Practice action limit exceeded.")

    def _record(self):
        if self.recorded:
            return
        self.recorded = True
        for seat in range(self.n):
            self.stacks[self.player_at(seat)] = self.state.stacks[seat]
        self.results.append((self.state.stacks[self.hero] - self.start[self.hero]) / self.bb)
        self._count_stats()
        if not self.structure:
            return
        busted = [p for p in self.seats if self.stacks[p] == 0]
        place = len(self.seated) - len(busted) + 1
        # A bigger stack at the start of the hand finishes higher; equal stacks share the better place.
        for size in sorted({self.start[self.seat_of(p)] for p in busted}, reverse=True):
            tied = [p for p in busted if self.start[self.seat_of(p)] == size]
            for p in tied:
                self.places[p] = place
            place += len(tied)
        self.seated = [p for p in self.seated if self.stacks[p] > 0]
        if len(self.seated) == 1:
            self.places[self.seated[0]] = 1
        if 0 in self.places:
            self.over = True

    def contenders(self):
        """Seats that have not folded. The engine mucks losing hands at showdown, so its
        live flags cannot tell a showdown loser from a fold; the action history can."""
        folded = {r[0] for r in self.public if r[2] == "fold"}
        return [seat not in folded for seat in range(self.n)]

    def _count_stats(self):
        """Update every player's running statistics from this hand's public actions."""
        live = self.contenders()
        showdown = sum(live) >= 2
        reached = max([r[1] for r in self.public] + [0])
        flop = reached >= 1 or len(self.board) >= 3
        preflop_raisers = [r[0] for r in self.public if r[1] == 0 and r[2] in ("raise", "allin")]
        aggressor = preflop_raisers[-1] if preflop_raisers else None
        for seat in range(self.n):
            c = self.hud[self.player_at(seat)]
            mine = [r for r in self.public if r[0] == seat]
            pre = [r for r in mine if r[1] == 0]
            c["hands"] += 1
            c["vpip"] += any(r[2] in ("call", "raise", "allin") for r in pre)
            c["pfr"] += any(r[2] in ("raise", "allin") for r in pre)
            facing_one = [r for r in pre if r[6] == 1]
            if facing_one:
                c["three_opp"] += 1
                c["three"] += facing_one[0][2] in ("raise", "allin")
            opened = any(r[2] in ("raise", "allin") and r[6] == 0 for r in pre)
            facing_three = [r for r in pre if r[6] >= 2]
            if opened and facing_three:
                c["fold3_opp"] += 1
                c["fold3"] += facing_three[0][2] == "fold"
            folded_pre = any(r[2] == "fold" for r in pre)
            saw = flop and not folded_pre
            c["saw_flop"] += saw
            flop_acts = [r for r in mine if r[1] == 1]
            if seat == aggressor and flop_acts and flop_acts[0][4] == 0:
                c["cbet_opp"] += 1
                c["cbet"] += flop_acts[0][2] in ("raise", "allin")
            facing = [r for r in flop_acts if r[4] > 0]
            if facing:
                c["fold_bet_opp"] += 1
                c["fold_bet"] += facing[0][2] == "fold"
            post = [r for r in mine if r[1] >= 1]
            c["post_aggr"] += sum(r[2] in ("raise", "allin") for r in post)
            c["post_call"] += sum(r[2] == "call" for r in post)
            c["post_fold"] += sum(r[2] == "fold" for r in post)
            if saw and showdown and live[seat]:
                c["wtsd"] += 1
                c["wsd"] += self.state.stacks[seat] > self.start[seat]

    def act(self, action, amount=0):
        if not self.state.status or self.state.actor_index != self.hero:
            raise ValueError("Deal a new hand.")
        self._act(self.hero, action, amount)
        self._advance()

    # ----- what the window may show --------------------------------------
    def tournament(self):
        if not self.structure:
            return None
        s = self.structure
        level = s.level(self.hand_no)
        stacks = [self.start[seat] for seat in range(self.n)]
        shares = dict(zip(self.seats, icm(stacks, s.payouts[:self.n])))
        nxt = LEVELS[min(level + 1, len(LEVELS) - 1)]
        place = self.places.get(0)
        return {"speed": self.speed, "level": level + 1, "blinds": LEVELS[level], "next": nxt,
                "hands_left": s.hands_left_in_level(self.hand_no), "players_left": len(self.seated),
                "entrants": self.players, "payouts": s.payouts, "places": dict(self.places),
                "icm": shares, "over": self.over, "hero_place": place,
                "hero_prize": None if place is None else (s.payouts[place - 1] if place <= len(s.payouts) else 0.)}

    def view(self):
        """Lists are indexed by engine seat; `order[k]` is the seat of player k (0 = hero), None when out."""
        s = self.state
        pending = bool(s.status and s.actor_index == self.hero)
        done = not s.status
        live = self.contenders()
        seats = range(self.n)
        shown = {}
        if done and sum(live) >= 2:
            shown = {i: self._holes[i] for i in seats if live[i] and i != self.hero}
        return {
            "hole": self._holes[self.hero], "board": self.board, "hero": self.hero,
            "players": self.n, "chairs": self.players, "bb": self.bb, "depth_bb": self.depth_bb,
            "stacks": list(s.stacks), "bets": list(s.bets), "active": live,
            "pot": s.total_pot_amount, "hand_no": self.hand_no, "pending": pending, "done": done,
            "net_bb": (s.stacks[self.hero] - self.start[self.hero]) / self.bb if done else None,
            "deltas": [(s.stacks[i] - self.start[i]) / self.bb for i in seats] if done else None,
            "positions": [position_name(i, self.n) for i in seats],
            "names": [self.names[self.player_at(i)] for i in seats],
            "strategies": [None if self.player_at(i) == 0 else self.lineup[self.player_at(i) - 1] for i in seats],
            "order": [self.seat_of(p) for p in range(self.players)],
            "roster": [{"name": self.names[p], "strategy": None if p == 0 else self.lineup[p - 1],
                        "place": self.places.get(p), "chips": self.stacks[p],
                        "hud": None if p == 0 else hud_numbers(self.hud[p])} for p in range(self.players)],
            "history": list(self.history), "last_action": dict(self.last_action), "notes": list(self.notes),
            "street": max(0, self.street), "shown": shown, "format": self.format,
            "tournament": self.tournament(),
            "observation": asdict(self.observation()) if pending else None,
        }

    def session(self):
        hands = len(self.results)
        total = sum(self.results)
        running, series = 0., [0.]
        for value in self.results:
            running += value
            series.append(running)
        return {"hands": hands, "net_bb": total, "bb_per_100": 100 * total / hands if hands else 0.,
                "series": series, "best": max(self.results, default=0.), "worst": min(self.results, default=0.),
                "rebuys": self.rebuys}


# ----- coach -------------------------------------------------------------
def action_title(result, bb=BB):
    def units(chips):
        value = chips / bb
        return f"{value:.0f}" if value == int(value) else f"{value:.1f}"
    action = result["action"]
    if action == "raise":
        if result.get("all_in"):
            return f"All-in · {units(result['raise_to'])} bb"
        return f"Raise to {units(result['raise_to'])} bb"
    if action == "call":
        return f"Call {units(result['call_cost'])} bb"
    return action.capitalize()


def value_title(o, index, raise_to):
    """Short name of a network action: fold, call, or a raise with its size."""
    action = "fold" if index == 0 else "raise" if index > 1 else "call" if o.to_call else "check"
    return action_title({"action": action, "raise_to": raise_to, "call_cost": o.to_call,
                         "all_in": action == "raise" and raise_to == o.max_raise_to}, o.big_blind)


def value_text(value, unit):
    """+0.42 bb in a cash game, +1.3% of the prize pool in a tournament, +0.24% below one per cent."""
    sign = "+" if value >= 0 else "−"
    if unit == "prize":
        return f"{sign}{abs(value):.{1 if abs(value) >= .01 else 2}%}"
    return f"{sign}{abs(value):.2f} bb"


def value_rows(data, result, limit=5):
    """What the coach card shows when the policy values its actions: best first, always with fold and call.

    `share` is how often the policy takes the action.
    """
    rows = result.get("policy_details", {}).get("values")
    if not rows:
        return []
    o = validate(data)
    ranked = sorted(rows, key=lambda r: -r["value"])
    room = limit - sum(r["action"] != "raise" for r in rows)
    share = {id(r): float(r.get("probability", r is ranked[0])) for r in rows}
    raises = sorted((r for r in ranked if r["action"] == "raise"), key=lambda r: not share[id(r)])[:room]
    keep = [r for r in ranked if r["action"] != "raise" or r in raises]
    return [{"title": value_title(o, 0 if r["action"] == "fold" else 1 if r["action"] == "call" else 2, r["raise_to"]),
             "kind": r["action"], "value": r["value"], "unit": r["unit"], "text": value_text(r["value"], r["unit"]),
             "share": share[id(r)]} for r in keep]


def explain(data):
    """Plain facts about a spot. None of these is an EV estimate."""
    o = validate(data)
    eq = equity(tuple(sorted(o.hole)), o.board, o.active - 1)
    need = o.to_call / (o.pot + o.to_call) if o.to_call else 0.
    before = max(1, o.pot - o.to_call)
    folded = {r[0] for r in o.history if r[2] == "fold"}
    acted = {r[0] for r in o.history} - folded - {o.seat}
    range_eq = hero_equity(o) if acted else None
    facts = {
        "hand": hand_key(o.hole), "position": position_name(o.seat, o.players),
        "street": STREETS[(0, 0, 0, 1, 2, 3)[len(o.board)]],
        "equity": eq, "range_equity": range_eq, "required_equity": need, "opponents": o.active - 1,
        "spr": o.stack / max(o.pot, o.big_blind),
        "stack_bb": o.stack / o.big_blind, "pot_bb": o.pot / o.big_blind,
        "to_call_bb": o.to_call / o.big_blind,
        "mdf": before / (before + o.to_call) if o.to_call else None,
        "bet_fraction": o.to_call / before if o.to_call else None,
        "draw": draw_strength(o.hole, o.board) if o.board else 0.,
        "wetness": board_wetness(o.board) if o.board else 0.,
        "icm": call_check(o),
    }
    return facts


def mix_shares(distribution):
    """[(action, share)] with all raise sizes added up, most frequent first."""
    shares = Counter()
    for d in distribution:
        shares[d["action"]] += d["probability"]
    return shares.most_common()


def mix_text(shares, need):
    """'raises 60%, calls 30% and folds 10% of the time', or one verb alone."""
    verb = {"call": "calls" if need else "checks", "fold": "folds", "raise": "raises"}
    parts = [f"{verb[a]} {p:.0%}" for a, p in shares]
    return verb[shares[0][0]] if len(parts) == 1 else ", ".join(parts[:-1]) + f" and {parts[-1]} of the time"


def reasons(facts, result):
    """At most three short sentences for the coach card, built only from the facts above."""
    eq, need, ranged = facts["equity"], facts["required_equity"], facts.get("range_equity")
    rivals = facts["opponents"]
    versus = "one random hand" if rivals == 1 else f"{rivals} random hands"
    details = result.get("policy_details", {})
    path = details.get("policy_path", "heuristic")
    icm_check = facts.get("icm")
    shown = ranged if ranged is not None else eq
    if ranged is not None:
        lead = f"{ranged:.0%} equity against their likely ranges ({eq:.0%} against {versus})"
    else:
        lead = f"{eq:.0%} equity against {versus}"
    if icm_check:
        out = [f"{lead}. Under ICM a call needs {icm_check['required']:.0%}; chips alone would need "
               f"{icm_check['chip_required']:.0%}."]
    elif need:
        gap = shown - need
        out = [f"{lead}; the price needs {need:.0%} ({'+' if gap >= 0 else '−'}{abs(gap):.0%})."]
    else:
        out = [f"{lead}; checking is free."]
    # Most specific explanation first; the card shows three lines.
    if result["action"] == "raise" and need and shown < need:
        out.append("Raising does not need the calling price: it can also win the pot when everyone folds.")
    if result["action"] == "fold" and need and shown > need and (path == "heuristic" or path.startswith("fallback")):
        out.append("It folds anyway: raw equity is discounted for the betting still to come and the raises already made.")
    if details.get("values"):
        name = {"call": "calling" if need else "checking", "fold": "folding", "raise": "raising"}
        shares, top = mix_shares(details.get("distribution") or [{"action": result["action"], "probability": 1.}]), {}
        for r in details["values"]:
            top[r["action"]] = max(top.get(r["action"], r["value"]), r["value"])
        mine = top.pop("call" if result["action"] == "check" else result["action"], 0.)
        other = max(top, key=top.get, default=None)
        close = details.get("close", True)
        if len(shares) > 1:
            out.insert(0, "A close decision, so it mixes." if close else f"The balanced mix {mix_text(shares, need)}.")
        elif other and mine > top[other]:
            gap = value_text(mine - top[other], details["values"][0]["unit"])
            out.insert(0, f"{name[shares[0][0]].capitalize()} is worth {gap} more than {name[other]}.")
        elif other:
            gap = value_text(top[other] - mine, details["values"][0]["unit"])
            out.insert(0, f"{name[other].capitalize()} looks {gap[1:]} better, "
                       + ("too close to matter here." if close else "but it keeps to the balanced mix until it knows the players."))
    elif path == "self_play_mix":
        shares = mix_shares(details["distribution"])
        out.insert(0, ("Always " if len(shares) == 1 else "With this hand it ") + mix_text(shares, need)
                   + (" here." if len(shares) == 1 else "."))
    elif details.get("scope"):
        out.append(details["scope"] + ".")
    if facts["street"] == "Preflop":
        out.append(f"{facts['hand']} from {facts['position']}, {facts['stack_bb']:.0f} bb behind.")
    else:
        if facts["draw"] >= .4:
            out.append("You hold a draw: " + ("flush and straight outs." if facts["draw"] > 1.1 else "outs to a straight or flush."))
        if facts["mdf"] is not None:
            out.append(f"Bet is {facts['bet_fraction']:.0%} of the pot; a balanced range continues about {facts['mdf']:.0%}.")
        out.append(f"Stack-to-pot ratio {facts['spr']:.1f}" + (" — committed territory." if facts["spr"] < 1.5 else "."))
    return out[:3]


def policy_share(action, amount, result):
    """How often the policy itself does this, when it reports a mix. Sizes within 35 % count as the same."""
    return share_of(result.get("policy_details", {}).get("distribution", ()), action, amount)


def grade(action, amount, result):
    """Compare what the player did with the coach. Sizes within 35 % count as the same.

    A policy that mixes has more than one right answer: anything it does at least one time in ten is a match.
    """
    if policy_share(action, amount, result) >= .1:
        return "match"
    mine = "call" if action in ("call", "check") else action
    theirs = "call" if result["action"] in ("call", "check") else result["action"]
    if mine != theirs:
        return "differs"
    if mine == "raise" and result["raise_to"]:
        ratio = amount / result["raise_to"]
        if not .65 <= ratio <= 1.35:
            return "size"
    return "match"


def matrix_hands():
    """Representative hole cards for each cell of the 13 x 13 grid, row by row."""
    rows = []
    for i, a in enumerate(RANKS):
        row = []
        for j, b in enumerate(RANKS):
            if i == j:
                row.append(((a + "s", b + "h"), 6, a + b))
            elif i < j:
                row.append(((a + "s", b + "s"), 4, a + b + "s"))
            else:
                row.append(((b + "s", a + "h"), 12, b + a + "o"))
        rows.append(row)
    return rows


class Coach:
    """Recommendations, side-by-side comparisons, preflop range matrices and opponent ranges."""

    def __init__(self, seed=None):
        self.advisor = Advisor(REGISTRY)
        if seed is not None:
            self.advisor.rng = random.Random(seed)
        self.agents = {}
        self.matrix_cache = {}
        self.agreed = self.sized = self.graded = 0

    def agent(self, sid):
        if sid not in self.agents or self.agents[sid].strategy is not REGISTRY[sid]:
            self.agents[sid] = Agent(REGISTRY[sid])
            self.advisor.agents.pop(sid, None)
            self.matrix_cache = {k: v for k, v in self.matrix_cache.items() if k[0] != sid}
        return self.agents[sid]

    def advise(self, data, sid):
        self.agent(sid)
        result = self.advisor.recommend(data, sid)
        result["all_in"] = result["action"] == "raise" and result["raise_to"] == data["max_raise_to"]
        facts = explain(data)
        result.update(title=action_title(result, data["big_blind"]), facts=facts, reasons=reasons(facts, result))
        return result

    def compare(self, data, sids, draw=.5):
        """Each policy's action on the same spot with the same random variate."""
        o = validate(data)
        rows = []
        for sid in sids:
            action, amount = self.agent(sid).decide(o, draw)
            if action == "call" and not o.to_call:
                action = "check"
            rows.append({"id": sid, "action": action, "kind": "call" if action == "check" else action,
                         "title": action_title({"action": action, "raise_to": amount, "call_cost": o.to_call,
                                                "all_in": action == "raise" and amount == o.max_raise_to}, o.big_blind)})
        return rows

    def record(self, action, amount, result):
        verdict = grade(action, amount, result)
        self.graded += 1
        self.agreed += verdict == "match"
        self.sized += verdict == "size"
        return verdict

    def agreement(self):
        return (self.agreed + self.sized) / self.graded if self.graded else None

    def _matrix_key(self, data, sid):
        return (sid, data["seat"], data["players"], data["active"], data["stack"], data["pot"],
                data["to_call"], data["bet"], data["street_raises"], data["min_raise_to"], data["max_raise_to"],
                tuple(tuple(r) for r in data.get("history", ())), tuple(data.get("payouts", ())))

    def matrix_rows(self, data, sid):
        """Yield the 13 rows of the preflop matrix one at a time (see `matrix`)."""
        base = validate(data)
        agent = self.agent(sid)
        soft = exploits(sid)
        if soft is not None and usable(base):
            yield from self.value_rows(base, soft)
            return
        if REGISTRY[sid].policy == "BalancedPlayer" and usable(base):
            yield from self.mix_rows(base)
            return
        for row in matrix_hands():
            cells = []
            for hole, weight, name in row:
                o = replace(base, hole=hole)
                counts = [0, 0, 0]
                for draw in MATRIX_DRAWS:
                    action, _ = agent.decide(o, draw)
                    counts[0 if action == "raise" else 2 if action == "fold" else 1] += 1
                share = [c / len(MATRIX_DRAWS) for c in counts]
                cells.append({"hand": name, "raise": share[0], "call": share[1], "fold": share[2], "combos": weight})
            yield cells

    def value_rows(self, o, soft=False):
        """Matrix rows for the value network, with what each action is worth for every hand."""
        legal, values, played, unit = preflop_choices(o, soft)
        for i, row in enumerate(matrix_hands()):
            cells = []
            for j, (_, weight, name) in enumerate(row):
                q, p = values[i * 13 + j], played[i * 13 + j]
                ranked = sorted(legal, key=lambda k: -q[k])
                raises = [k for k in ranked if k > 1][:1]
                shown = [k for k in ranked if k < 2 or k in raises]
                note = " · ".join(f"{value_title(o, k, legal[k])} {value_text(q[k], unit)}" for k in shown)
                cells.append({"hand": name, "raise": float(p[2:].sum()), "call": float(p[1]), "fold": float(p[0]),
                              "combos": weight, "note": note})
            yield cells

    def mix_rows(self, o):
        """Matrix rows for the balanced player, from its exact action mix."""
        p = preflop_mix(o)
        for i, row in enumerate(matrix_hands()):
            yield [{"hand": name, "raise": float(p[i * 13 + j, 2:].sum()), "call": float(p[i * 13 + j, 1]),
                    "fold": float(p[i * 13 + j, 0]), "combos": weight} for j, (_, weight, name) in enumerate(row)]

    def finish_matrix(self, data, sid, rows):
        totals, combos = [0., 0., 0.], 0
        for row in rows:
            for c in row:
                for k, key in enumerate(("raise", "call", "fold")):
                    totals[k] += c[key] * c["combos"]
                combos += c["combos"]
        result = {"cells": rows, "raise": totals[0] / combos, "call": totals[1] / combos,
                  "fold": totals[2] / combos, "position": position_name(data["seat"], data["players"]),
                  "facing": "unopened pot" if not data["street_raises"] else
                            f"{data['street_raises']} raise{'s' if data['street_raises'] > 1 else ''}"}
        if len(self.matrix_cache) > 400:
            self.matrix_cache.clear()
        self.matrix_cache[self._matrix_key(data, sid)] = result
        return result

    def cached_matrix(self, data, sid):
        if data["board"]:
            return None
        return self.matrix_cache.get(self._matrix_key(data, sid))

    def matrix(self, data, sid):
        """13x13 preflop action frequencies for the hero's current spot.

        Row/column order is AKQJT98765432; suited hands sit above the diagonal.
        Each cell is (raise, call, fold) over five fixed variates, so a mixed
        policy shows as a split cell. Returns None after the flop.
        """
        if data["board"]:
            return None
        cached = self.cached_matrix(data, sid)
        if cached is not None:
            return cached
        return self.finish_matrix(data, sid, list(self.matrix_rows(data, sid)))

    def opponent_range(self, data, seat):
        """The hero's estimate of one opponent's range in the current spot."""
        o = validate(data)
        seats, ranges = ranges_for(tuple(o.hole), tuple(o.board), o.players, o.big_blind, o.seat,
                                   tuple(tuple(r) for r in o.history))
        if seat not in ranges:
            return None
        w = ranges[seat]
        grid = class_weights(w)
        top = [class_name(i) for i in np.argsort(-grid)[:8] if grid[i] > .05]
        eq = equity_vs(tuple(o.hole), tuple(o.board), [w], 800, _seed(o.hole, o.board, o.history, seat))
        acted = [r for r in o.history if r[0] == seat]
        return {"seat": seat, "grid": [[float(grid[i * 13 + j]) for j in range(13)] for i in range(13)],
                "width": range_width(w), "top": top, "equity": eq, "actions": len(acted)}


# ----- strategy editor helpers -------------------------------------------
# Preflop spots for the editor's preview: table size, stack depth in big blinds,
# and the actions before the hero in engine order (seat 0 small blind, 1 big
# blind, then UTG and onward; the button acts last before the blinds).
PREVIEWS = {
    "UTG opens (6-max, 100 bb)": (6, 100, []),
    "Cutoff opens (6-max, 100 bb)": (6, 100, ["fold", "fold"]),
    "Button opens (6-max, 100 bb)": (6, 100, ["fold", "fold", "fold"]),
    "Small blind opens (6-max, 100 bb)": (6, 100, ["fold", "fold", "fold", "fold"]),
    "Big blind against a button open": (6, 100, ["fold", "fold", "fold", ("raise", 50), "fold"]),
    "Cutoff facing a button 3-bet": (6, 100, ["fold", "fold", ("raise", 50), ("raise", 150), "fold", "fold"]),
    "Button at 12 bb, folded to you": (6, 12, ["fold", "fold", "fold"]),
}


def preview_data(name):
    """Observation data for the hero (next to act) after the listed actions, from the engine itself."""
    players, depth, actions = PREVIEWS[name]
    auto = tuple(a for a in Automation if a != Automation.HOLE_DEALING)
    state = NoLimitTexasHoldem.create_state(auto, True, 0, (BB // 2, BB), BB, [depth * BB] * players, players)
    state.deck_cards = deque(next(Card.parse(c)) for c in CARD_TEXT)
    for i in range(players):
        state.deal_hole(2, i)
    public, raises, raiser = [], 0, None
    for action in actions:
        i = state.actor_index
        record = (state.checking_or_calling_amount, state.total_pot_amount, state.stacks[i], sum(state.statuses))
        if action == "fold":
            state.fold()
            kind, paid = "fold", 0
        elif action == "call":
            paid = state.checking_or_calling_amount
            state.check_or_call()
            kind = "call" if paid else "check"
        else:
            paid = action[1]
            all_in = paid == state.max_completion_betting_or_raising_to_amount
            state.complete_bet_or_raise_to(paid)
            kind = "allin" if all_in else "raise"
            raiser = i
        public.append((i, 0, kind, paid, record[0], record[1], raises, record[2], record[3]))
        raises += kind in ("raise", "allin")
    i = state.actor_index
    can = state.can_complete_bet_or_raise_to()
    live = sum(state.statuses)
    return asdict(Observation(
        tuple(repr(c) for c in state.hole_cards[i]), (), i, players, live, state.stacks[i], BB,
        state.total_pot_amount, state.checking_or_calling_amount, state.bets[i],
        state.min_completion_betting_or_raising_to_amount if can else None,
        state.max_completion_betting_or_raising_to_amount if can else None,
        i / (players - 1), raises, raiser == i, False, remaining=players, history=tuple(public),
        stacks=tuple(state.stacks), bets=tuple(state.bets)))


def draft_matrix(data, strategy):
    """The preflop matrix of an unsaved strategy (no caching)."""
    agent = Agent(strategy)
    base = validate(data)
    rows = []
    for row in matrix_hands():
        cells = []
        for hole, weight, name in row:
            counts = [0, 0, 0]
            for draw in MATRIX_DRAWS:
                action, _ = agent.decide(replace(base, hole=hole), draw)
                counts[0 if action == "raise" else 2 if action == "fold" else 1] += 1
            share = [c / len(MATRIX_DRAWS) for c in counts]
            cells.append({"hand": name, "raise": share[0], "call": share[1], "fold": share[2], "combos": weight})
        rows.append(cells)
    total = sum(c["combos"] for r in rows for c in r)
    split = {k: sum(c[k] * c["combos"] for r in rows for c in r) / total for k in ("raise", "call", "fold")}
    return {"cells": rows, **split}


def bet_presets(o):
    """Raise-to amounts for the size buttons; pot-fraction sizes postflop, bb multiples preflop."""
    lo, hi = o["min_raise_to"], o["max_raise_to"]
    if lo is None:
        return []
    clamp = lambda v: int(min(hi, max(lo, v)))
    if not o["board"]:
        base = o["bet"] + o["to_call"]
        if o["street_raises"] == 0:
            sizes = [("2.2×", 2.2 * o["big_blind"]), ("2.5×", 2.5 * o["big_blind"]), ("3×", 3 * o["big_blind"])]
        else:
            sizes = [("2.5×", 2.5 * base), ("3×", 3 * base), ("4×", 4 * base)]
    else:
        after_call = o["pot"] + o["to_call"]
        sizes = [(label, o["bet"] + o["to_call"] + f * after_call)
                 for label, f in (("⅓", 1 / 3), ("½", .5), ("¾", .75), ("Pot", 1.))]
    out, seen = [], set()
    for label, value in sizes + [("All-in", hi)]:
        value = clamp(value)
        if value not in seen:
            seen.add(value)
            out.append((label, value))
    return out


def autoplay(table, coach, sid, hands, on_decision=None):
    """Let one policy play the hero seat; used by the demo mode and by tests."""
    start = time.perf_counter()
    for n in range(hands):
        if table.over:
            break
        if n or not table.state.status:
            if not table.state.status:
                table.new_hand()
        while table.state.status and table.state.actor_index == table.hero:
            data = table.view()["observation"]
            result = coach.advisor.recommend(data, sid)
            if on_decision:
                on_decision(data, result)
            table.act(result["action"], result["raise_to"] or 0)
    return time.perf_counter() - start
