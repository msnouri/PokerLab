"""Review window: your saved Agent Lab decisions, graded against any policy.

Leaks by position and street, the spots where you and the policy chose
differently (most value lost first), and a replay of each spot on the
same table drawing the lab uses. Everything is read from the local session
file; `sessions.py` explains how the lost value is estimated.
"""
import json
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget, QHeaderView)

from .lab import (FAINT, GOLD, MINT, MUTED, RED, TEXT, TableView, card, fill_strategies, label, ordinal)
from .labmodel import Coach, MATRIX_DRAWS, REGISTRY, STREETS, TABLE_SIZES, action_title, explain, reasons
from .model import validate
from .sessions import (POSITIONS, STREET_NAMES, disagreements, estimated_cost, kind, leak_table, regrade,
                       summary, tendencies, unpack_view)

ACTIONS = ("fold", "call", "raise")


def mix(a, b, t):
    a, b = a.lstrip("#"), b.lstrip("#")
    rgb = [round(int(a[k:k + 2], 16) + (int(b[k:k + 2], 16) - int(a[k:k + 2], 16)) * t) for k in (0, 2, 4)]
    return "#" + "".join(f"{x:02x}" for x in rgb)


def rate_color(rate):
    """Red below half agreement, gold around two thirds, mint at full agreement."""
    if rate < .66:
        return mix("#6b3a3f", "#7a6431", max(0., (rate - .3) / .36))
    return mix("#7a6431", "#2f6d5a", (rate - .66) / .34)


class ReviewWindow(QMainWindow):
    def __init__(self, store, current=None, coach="S55"):
        super().__init__()
        self.setWindowTitle("PokerLab — Review")
        self.resize(1380, 900)
        self.store = store
        self.coach = Coach(1)
        self.filter = None
        self.rows = []
        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 14, 20, 14)
        outer.setSpacing(12)
        bar = QHBoxLayout()
        bar.addWidget(label("POKERLAB", "brand", wrap=False))
        bar.addWidget(label("REVIEW", "tag", wrap=False))
        bar.addSpacing(16)
        self.session_box = QComboBox()
        self.session_box.setMinimumWidth(440)
        self.policy = QComboBox()
        self.policy.setMinimumWidth(280)
        fill_strategies(self.policy, first=coach if coach in REGISTRY else "S55")
        self.policy.setToolTip("Grade every stored decision against this policy (same random variate for each spot)")
        bar.addWidget(self.session_box)
        bar.addStretch()
        bar.addWidget(label("Grade against", "muted", wrap=False))
        bar.addWidget(self.policy)
        self.export_button = QPushButton("Export CSV")
        self.export_button.clicked.connect(self.export)
        self.delete_button = QPushButton("Delete session")
        self.delete_button.clicked.connect(self.delete)
        bar.addWidget(self.export_button)
        bar.addWidget(self.delete_button)
        outer.addLayout(bar)
        # Tiles
        tiles = QHBoxLayout()
        tiles.setSpacing(10)
        self.tile = {}
        for key, title in (("hands", "Hands"), ("decisions", "Your decisions"), ("agreement", "Agreement"),
                           ("rate", "bb / 100"), ("cost", "Value lost (bb)"), ("tournaments", "Sit and gos")):
            value = label("—", "stat", wrap=False)
            self.tile[key] = value
            tiles.addWidget(card(value, label(title, "faint", wrap=False), spacing=2))
        outer.addLayout(tiles)
        # Leaks and tendencies
        middle = QHBoxLayout()
        middle.setSpacing(12)
        self.leak_grid = QGridLayout()
        self.leak_grid.setHorizontalSpacing(6)
        self.leak_grid.setVerticalSpacing(6)
        self.leak_note = label("Agreement with the grading policy. Click a cell to list its disagreements.", "faint")
        middle.addWidget(card(label("LEAKS BY POSITION AND STREET", "tag", wrap=False), self.leak_grid,
                              self.leak_note), 3)
        self.tend_grid = QGridLayout()
        self.tend_grid.setHorizontalSpacing(6)
        self.tend_grid.setVerticalSpacing(6)
        self.tend_note = label("", "muted")
        middle.addWidget(card(label("YOU VERSUS THE POLICY", "tag", wrap=False), self.tend_grid, self.tend_note), 2)
        outer.addLayout(middle)
        # Disagreements and replay
        bottom = QHBoxLayout()
        bottom.setSpacing(12)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Hand", "Position", "Street", "You", "Policy", "Pot bb", "Lost bb"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self.replay)
        self.list_tag = label("SPOTS YOU PLAYED DIFFERENTLY", "tag", wrap=False)
        bottom.addWidget(card(self.list_tag, self.table), 5)
        self.felt = TableView()
        self.felt.setMinimumSize(420, 260)
        self.replay_title = label("Select a spot to replay it", "action")
        self.replay_title.setStyleSheet("font-size: 19px;")
        self.replay_why = label("", "muted")
        self.replay_compare = label("", "faint")
        bottom.addWidget(card(label("REPLAY", "tag", wrap=False), self.felt, self.replay_title, self.replay_why,
                              self.replay_compare), 6)
        outer.addLayout(bottom, 1)
        self.setCentralWidget(root)
        self.session_box.currentIndexChanged.connect(self.render)
        self.policy.currentIndexChanged.connect(self.render)
        self.load(current)

    # ----- data --------------------------------------------------------------
    def load(self, current=None):
        self.session_box.blockSignals(True)
        self.session_box.clear()
        self.session_box.addItem("All sessions", None)
        for s in self.store.sessions():
            when = datetime.fromtimestamp(s["started"]).strftime("%b %d %H:%M")
            kind_ = "Sit and go" if s["format"] == "sng" else "Cash"
            size = TABLE_SIZES.get(s["players"], f"{s['players']} players").lower()
            result = (f"{ordinal(s['place'])} place" if s["place"] else f"{s['hands']} hands") if s["format"] == "sng" \
                else f"{s['hands']} hands · {s['net_bb']:+.1f} bb"
            self.session_box.addItem(f"#{s['id']} · {when} · {kind_} {size} · {result}", s["id"])
        index = self.session_box.findData(current) if current else 0
        self.session_box.setCurrentIndex(max(0, index))
        self.session_box.blockSignals(False)
        self.render()

    def selected(self):
        return self.session_box.currentData()

    def render(self, *_):
        session = self.selected()
        sessions = [s for s in self.store.sessions() if session is None or s["id"] == session]
        decisions = self.store.decisions(session)
        hands = self.store.hands(session)
        sid = self.policy.currentData()
        self.decisions = regrade(decisions, sid) if decisions else []
        s = summary(sessions, hands, self.decisions)
        self.tile["hands"].setText(str(s["hands"]))
        self.tile["decisions"].setText(str(s["decisions"]))
        self.tile["agreement"].setText("—" if s["agreement"] is None else f"{s['agreement']:.0%}")
        self.tile["rate"].setText("—" if s["bb_per_100"] is None else f"{s['bb_per_100']:+.0f}")
        self.tile["cost"].setText(f"{s['estimated_cost_bb']:.1f}" if s["decisions"] else "—")
        self.tile["tournaments"].setText("—" if not s["tournaments"] else
                                         f"{s['tournaments']} · avg {s['average_place']:.1f}")
        self.render_leaks()
        self.render_tendencies()
        self.render_list()

    def clear_grid(self, grid):
        while grid.count():
            w = grid.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()

    def render_leaks(self):
        self.clear_grid(self.leak_grid)
        table = leak_table(self.decisions)
        if not table:
            self.leak_grid.addWidget(label("No saved decisions yet. Play some hands in Coach or Quiz mode, "
                                           "then come back.", "muted"), 0, 0)
            return
        for j, name in enumerate(STREET_NAMES):
            self.leak_grid.addWidget(label(name.upper(), "faint", wrap=False), 0, j + 1)
        positions = [p for p in POSITIONS if p in table]
        for i, pos in enumerate(positions, 1):
            self.leak_grid.addWidget(label(pos, "muted", wrap=False), i, 0)
            for j in range(4):
                agreed, total = table[pos].get(j, (0, 0))
                cell = QPushButton(f"{agreed / total:.0%} · {total}" if total else "·")
                cell.setEnabled(bool(total))
                chosen = self.filter == (pos, j)
                style = f"background:{rate_color(agreed / total) if total else '#111d25'}; border-radius:7px; padding:7px;"
                style += f" border: 2px solid {GOLD};" if chosen else " border: 1px solid #1d2c36;"
                cell.setStyleSheet(style + f" color:{TEXT if total else FAINT};")
                cell.clicked.connect(lambda _, key=(pos, j): self.set_filter(key))
                self.leak_grid.addWidget(cell, i, j + 1)

    def render_tendencies(self):
        self.clear_grid(self.tend_grid)
        counts = tendencies(self.decisions)
        total = sum(counts.values())
        self.tend_grid.addWidget(label("you ↓  ·  policy →", "faint", wrap=False), 0, 0)
        for j, theirs in enumerate(ACTIONS):
            self.tend_grid.addWidget(label(theirs.capitalize(), "faint", wrap=False), 0, j + 1)
        for i, mine in enumerate(ACTIONS, 1):
            self.tend_grid.addWidget(label(mine.capitalize(), "muted", wrap=False), i, 0)
            for j, theirs in enumerate(ACTIONS, 1):
                n = counts.get((mine, theirs), 0)
                box = label(str(n) if n else "·", wrap=False)
                box.setAlignment(Qt.AlignmentFlag.AlignCenter)
                same = mine == theirs
                box.setStyleSheet(f"background:{'#1d3b34' if same and n else '#3a2a2e' if n else '#111d25'};"
                                  f" border-radius:7px; padding:8px; font-weight:600;")
                self.tend_grid.addWidget(box, i, j)
        folds = counts.get(("fold", "call"), 0) + counts.get(("fold", "raise"), 0)
        loose = counts.get(("call", "fold"), 0) + counts.get(("raise", "fold"), 0)
        passive = counts.get(("call", "raise"), 0)
        aggressive = counts.get(("raise", "call"), 0)
        if not total:
            self.tend_note.setText("")
            return
        times = lambda n: "once" if n == 1 else f"{n} times"
        clauses = [text + " " + times(n) for text, n in (
            ("folded where it continues", folds), ("continued where it folds", loose),
            ("called or checked where it raises", passive), ("raised where it calls or checks", aggressive)) if n]
        if not clauses:
            self.tend_note.setText("You took the same action as the policy in every spot.")
            return
        joined = clauses[0] if len(clauses) == 1 else ", ".join(clauses[:-1]) + " and " + clauses[-1]
        self.tend_note.setText(f"You {joined}.")

    def set_filter(self, key):
        self.filter = None if self.filter == key else key
        self.render_leaks()
        self.render_list()

    def render_list(self):
        rows = disagreements(self.decisions)
        if self.filter:
            pos, street = self.filter
            rows = [r for r in rows if r["position"] == pos and r["street"] == street]
            self.list_tag.setText(f"SPOTS YOU PLAYED DIFFERENTLY · {pos} · {STREET_NAMES[street].upper()}")
        else:
            self.list_tag.setText("SPOTS YOU PLAYED DIFFERENTLY · MOST VALUE LOST FIRST")
        self.rows = rows
        self.table.setRowCount(len(rows))
        for k, r in enumerate(rows):
            bb = json.loads(r["observation"])["big_blind"]
            def amount(action, chips):
                return f"{action.capitalize()} {chips / bb:.1f}".rstrip("0").rstrip(".") if action == "raise" else action.capitalize()
            values = [str(r["hand_no"]), r["position"], STREET_NAMES[r["street"]], amount(r["action"], r["amount"]),
                      amount(r["coach_action"], r["coach_amount"]), f"{r['pot_bb']:.1f}",
                      "—" if r["cost"] is None else f"{r['cost']:.1f}"]
            for j, v in enumerate(values):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(k, j, item)
        if rows:
            self.table.selectRow(0)
        else:
            self.felt.set_view(None)
            self.replay_title.setText("No disagreements here" if self.decisions else "Nothing saved yet")
            self.replay_why.setText("")
            self.replay_compare.setText("")

    def replay(self):
        picked = self.table.selectionModel().selectedRows()
        if not picked or picked[0].row() >= len(self.rows):
            return
        d = self.rows[picked[0].row()]
        view = unpack_view(d["view"])
        self.felt.set_view(view)
        data = json.loads(d["observation"])
        sid = self.policy.currentData()
        o = validate(data)
        agent = self.coach.agent(sid)
        # The grade uses the variate 0.5; the other variates show how the policy mixes here.
        mix = {}
        for draw in MATRIX_DRAWS:
            action, _ = agent.decide(o, draw)
            name = "check" if action == "call" and not o.to_call else action
            mix[name] = mix.get(name, 0) + 1
        action, amount = agent.decide(o, .5)
        if action == "call" and not o.to_call:
            action = "check"
        result = {"action": action, "raise_to": amount if action == "raise" else None, "call_cost": o.to_call,
                  "all_in": action == "raise" and amount == o.max_raise_to, "policy_details": agent.last_details}
        title = action_title(result, o.big_blind)
        facts = explain(data)
        you = d["action"].capitalize() + (f" to {d['amount'] / data['big_blind']:.1f} bb" if d["action"] == "raise" else "")
        self.replay_title.setText(f"You: {you}  ·  {sid}: {title}")
        cost = estimated_cost(d)
        lines = ["•  " + r for r in reasons(facts, result)]
        if len(mix) > 1:
            lines.append("•  " + sid + " mixes here: " + ", ".join(f"{k} {v} in {len(MATRIX_DRAWS)}" for k, v in
                                                                   sorted(mix.items(), key=lambda x: -x[1])) + ".")
        if cost is not None:
            lines.append(f"•  Your line gave up about {cost:.1f} bb compared with the best action (T10's values)."
                         if d.get("loss") is not None else
                         f"•  Your line cost about {cost:.1f} bb on this street (pot odds only).")
        self.replay_why.setText("\n".join(lines))
        others = [s for s in ("T10", "S55", "T07", "T04") if s != sid and s in REGISTRY]
        rows = self.coach.compare(data, others)
        self.replay_compare.setText("Others here:  " + "   ·   ".join(f"{r['id']} {r['title']}" for r in rows))

    # ----- actions -----------------------------------------------------------
    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export decisions", str(Path.home() / "pokerlab-decisions.csv"),
                                              "CSV files (*.csv)")
        if path:
            count = self.store.export_csv(path, self.selected())
            self.replay_compare.setText(f"Exported {count} decisions to {path}")

    def delete(self):
        session = self.selected()
        if session is None:
            return
        answer = QMessageBox.question(self, "Delete session", f"Delete session #{session} and its decisions?")
        if answer == QMessageBox.StandardButton.Yes:
            self.store.delete(session)
            self.load()
