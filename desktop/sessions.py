"""Local record of Agent Lab sessions, and the analysis the review window shows.

One SQLite file in the user's PokerLab data folder (set POKERLAB_DATA_DIR to
move it). Every hero decision is stored with the observation, a snapshot of
the table for replay, the action taken and the coach's action. Nothing here
talks to the network.

The cost of a decision is what the value network (T10) says it gave up
compared with the best action, in big blinds, so it covers raises and sizes
and the betting still to come. What T10 itself does at least one time in ten
costs nothing, and neither do differences within the network's error. Decisions
saved without every seat's stack fall back to a one-street pot-odds estimate
for fold-or-call spots.
"""
from collections import Counter, defaultdict
import csv
import json
import sqlite3
import time
from pathlib import Path

from pokerlab.custom import data_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY, started REAL, ended REAL, format TEXT, players INTEGER, depth_bb INTEGER,
  speed TEXT, coach TEXT, opponents TEXT, seed INTEGER, hands INTEGER DEFAULT 0, net_bb REAL DEFAULT 0,
  place INTEGER, prize REAL);
CREATE TABLE IF NOT EXISTS hands (
  id INTEGER PRIMARY KEY, session INTEGER, hand_no INTEGER, at REAL, position TEXT, hole TEXT, board TEXT,
  net_bb REAL, showdown INTEGER, log TEXT, level TEXT);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY, session INTEGER, hand_no INTEGER, at REAL, street INTEGER, position TEXT, mode TEXT,
  observation TEXT, view TEXT, action TEXT, amount INTEGER, coach TEXT, coach_action TEXT, coach_amount INTEGER,
  verdict TEXT, equity REAL, range_equity REAL, required REAL, icm_required REAL, pot_bb REAL, to_call_bb REAL,
  loss REAL);
CREATE INDEX IF NOT EXISTS decisions_session ON decisions(session);
CREATE INDEX IF NOT EXISTS hands_session ON hands(session);
"""
POSITIONS = ("UTG", "HJ", "CO", "BTN", "SB", "BB", "BTN/SB")
STREET_NAMES = ("Preflop", "Flop", "Turn", "River")
PLAYER_MODES = ("coach", "quiz")


def default_path():
    return data_dir() / "sessions.sqlite3"


def pack_view(view):
    """JSON for a table snapshot; dict keys become strings, so unpack_view restores them."""
    keep = {k: v for k, v in view.items() if k != "observation"}
    return json.dumps(keep, separators=(",", ":"))


def unpack_view(text):
    view = json.loads(text)
    for key in ("shown", "last_action"):
        view[key] = {int(k): v for k, v in view.get(key, {}).items()}
    view["shown"] = {k: tuple(v) for k, v in view["shown"].items()}
    view["hole"] = tuple(view["hole"])
    view["board"] = tuple(view["board"])
    if view.get("tournament"):
        t = view["tournament"]
        t["icm"] = {int(k): v for k, v in t.get("icm", {}).items()}
        t["places"] = {int(k): v for k, v in t.get("places", {}).items()}
    view["observation"] = None
    return view


def decision_loss(observation, action, amount=0, soft=False):
    """Big blinds an action gave up compared with the best one, by the value network; None when it cannot say.

    Saved decisions are always graded by T10. `soft` uses T11's values instead.
    """
    from pokerlab.library.learned import action_loss
    from .model import validate
    try:
        return action_loss(validate(dict(observation)), action, int(amount or 0), soft)
    except (KeyError, TypeError, ValueError):
        return None


class Store:
    def __init__(self, path=None):
        self.path = Path(path) if path else default_path()
        self.db = sqlite3.connect(str(self.path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        if "loss" not in {r["name"] for r in self.db.execute("PRAGMA table_info(decisions)")}:
            self.db.execute("ALTER TABLE decisions ADD COLUMN loss REAL")  # files from before December 2026
        self.db.commit()

    def close(self):
        self.db.close()

    def start_session(self, fmt, players, depth_bb, speed, coach, opponents, seed=None):
        cur = self.db.execute(
            "INSERT INTO sessions (started, format, players, depth_bb, speed, coach, opponents, seed) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (time.time(), fmt, players, depth_bb, speed, coach, json.dumps(list(opponents)), seed))
        self.db.commit()
        return cur.lastrowid

    def add_decision(self, session, hand_no, view, observation, action, amount, advice, verdict, mode):
        facts = advice["facts"]
        icm_check = facts.get("icm")
        self.db.execute(
            "INSERT INTO decisions (session, hand_no, at, street, position, mode, observation, view, action, amount, "
            "coach, coach_action, coach_amount, verdict, equity, range_equity, required, icm_required, pot_bb, "
            "to_call_bb, loss) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (session, hand_no, time.time(), view["street"], facts["position"], mode, json.dumps(observation),
             pack_view(view), action, int(amount or 0), advice["strategy"], advice["action"],
             int(advice["raise_to"] or 0), verdict, facts["equity"], facts.get("range_equity"),
             facts["required_equity"], icm_check["required"] if icm_check else None,
             facts["pot_bb"], facts["to_call_bb"], decision_loss(observation, action, amount)))
        self.db.commit()

    def add_hand(self, session, view, log, level=None):
        hero = view["hero"]
        self.db.execute(
            "INSERT INTO hands (session, hand_no, at, position, hole, board, net_bb, showdown, log, level) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (session, view["hand_no"], time.time(), view["positions"][hero], " ".join(view["hole"]),
             " ".join(view["board"]), view["net_bb"], int(bool(view["shown"])), json.dumps(log), level))
        self.db.execute("UPDATE sessions SET hands = hands + 1, net_bb = net_bb + ?, ended = ? WHERE id = ?",
                        (view["net_bb"], time.time(), session))
        self.db.commit()

    def finish(self, session, place=None, prize=None):
        self.db.execute("UPDATE sessions SET ended = ?, place = COALESCE(?, place), prize = COALESCE(?, prize) "
                        "WHERE id = ?", (time.time(), place, prize, session))
        self.db.commit()

    def sessions(self):
        rows = self.db.execute("SELECT * FROM sessions WHERE hands > 0 OR id IN (SELECT session FROM decisions) "
                               "ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def decisions(self, session=None):
        sql = "SELECT * FROM decisions" + (" WHERE session = ?" if session else "") + " ORDER BY id"
        rows = [dict(r) for r in self.db.execute(sql, (session,) if session else ()).fetchall()]
        missing = [r for r in rows if r["loss"] is None and r["mode"] in PLAYER_MODES]
        for r in missing:
            r["loss"] = decision_loss(json.loads(r["observation"]), r["action"], r["amount"])
        if missing:
            self.db.executemany("UPDATE decisions SET loss = ? WHERE id = ?", [(r["loss"], r["id"]) for r in missing])
            self.db.commit()
        return rows

    def hands(self, session=None):
        sql = "SELECT * FROM hands" + (" WHERE session = ?" if session else "") + " ORDER BY id"
        return [dict(r) for r in self.db.execute(sql, (session,) if session else ()).fetchall()]

    def delete(self, session):
        for table in ("decisions", "hands"):
            self.db.execute(f"DELETE FROM {table} WHERE session = ?", (session,))
        self.db.execute("DELETE FROM sessions WHERE id = ?", (session,))
        self.db.commit()

    def export_csv(self, path, session=None):
        rows = self.decisions(session)
        fields = ["session", "hand_no", "street", "position", "mode", "action", "amount", "coach", "coach_action",
                  "coach_amount", "verdict", "equity", "range_equity", "required", "icm_required", "pot_bb",
                  "to_call_bb", "estimated_cost_bb", "recorded_range_equity"]
        with Path(path).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                current = refresh_river(row)
                writer.writerow({**current, "estimated_cost_bb": estimated_cost(current),
                                 "recorded_range_equity": row["range_equity"]})
        return len(rows)


# ----- analysis ------------------------------------------------------------
def kind(action):
    return "call" if action in ("call", "check") else action


def estimated_cost(d):
    """Big blinds the decision gave up, or None when there is no estimate (see the module text)."""
    if d.get("loss") is not None:
        return round(d["loss"], 2)
    if d["verdict"] != "differs" or {kind(d["action"]), kind(d["coach_action"])} != {"fold", "call"}:
        return None
    eq = d["range_equity"] if d["range_equity"] is not None else d["equity"]
    pot, price = d["pot_bb"], d["to_call_bb"]
    value = eq * (pot + price) - price
    return round(max(0., value if kind(d["action"]) == "fold" else -value), 2)


def player_decisions(decisions):
    return [d for d in decisions if d["mode"] in PLAYER_MODES]


def leak_table(decisions):
    """Agreement with the coach by position and street: {position: {street: (agreed, total)}}."""
    table = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for d in player_decisions(decisions):
        cell = table[d["position"]][d["street"]]
        cell[0] += d["verdict"] in ("match", "size")
        cell[1] += 1
    return {p: {s: tuple(v) for s, v in streets.items()} for p, streets in table.items()}


def tendencies(decisions):
    """Counts of (your action, coach action) pairs, e.g. ('fold', 'call')."""
    return Counter((kind(d["action"]), kind(d["coach_action"])) for d in player_decisions(decisions))


def disagreements(decisions):
    rows = [d for d in player_decisions(decisions) if d["verdict"] == "differs"]
    for d in rows:
        d["cost"] = estimated_cost(d)
    return sorted(rows, key=lambda d: (d["cost"] is None, -(d["cost"] or 0), -d["pot_bb"]))


def summary(sessions, hands, decisions):
    mine = player_decisions(decisions)
    agreed = sum(d["verdict"] in ("match", "size") for d in mine)
    net = sum(h["net_bb"] for h in hands)
    costs = [c for c in (estimated_cost(d) for d in mine) if c is not None]
    tours = [s for s in sessions if s["format"] == "sng" and s["place"]]
    return {"sessions": len(sessions), "hands": len(hands), "decisions": len(mine),
            "net_bb": net, "bb_per_100": 100 * net / len(hands) if hands else None,
            "agreement": agreed / len(mine) if mine else None, "estimated_cost_bb": sum(costs),
            "tournaments": len(tours),
            "average_place": sum(s["place"] for s in tours) / len(tours) if tours else None,
            "prize_share": sum(s["prize"] or 0 for s in tours) / len(tours) if tours else None}


def refresh_river(row, observation=None):
    """Refresh legacy heads-up river equity in memory, preserving the original record."""
    if row["street"] != 3 or row["range_equity"] is None:
        return row
    from .model import validate
    from pokerlab.ranges import hero_equity
    o = observation or validate(json.loads(row["observation"]))
    if o.active != 2 or not o.history:
        return row
    return {**row, "range_equity": hero_equity(o)}


def regrade(decisions, sid):
    """Grade stored decisions against another policy; the same variate (0.5) for every spot."""
    from .labmodel import grade, REGISTRY
    from .model import validate
    from pokerlab.agent import Agent
    agent = Agent(REGISTRY[sid])
    out = []
    for d in player_decisions(decisions):
        o = validate(json.loads(d["observation"]))
        action, amount = agent.decide(o, .5)
        if action == "call" and not o.to_call:
            action = "check"
        result = {"action": action, "raise_to": amount if action == "raise" else None, "policy_details": agent.last_details}
        out.append({**refresh_river(d, o), "coach": sid, "coach_action": action, "coach_amount": amount if action == "raise" else 0,
                    "verdict": grade(d["action"], d["amount"], result)})
    return out
