"""Strategy editor: start from a heuristic, move its parameters, watch its
preflop range change, test it against the current table, auto-tune it, and
save it as a custom strategy (U01 to U99) that the lab, the opponents dialog
and the JSON bot can all use.
"""
from dataclasses import replace

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QGridLayout, QHBoxLayout, QLineEdit, QMessageBox,
                               QProgressBar, QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget)

from .lab import GOLD, KIND, MINT, MUTED, RED, RangeGrid, card, label
from .labmodel import PREVIEWS, REGISTRY, draft_matrix, preview_data, strategy_title, ordered_ids
from pokerlab.custom import delete_custom, save_custom
from pokerlab.tuning import QUICK, SPACE, editable, evaluate, summary, tune

# (field, group, label, help) for every editable parameter; bounds come from tuning.SPACE.
PARAMETERS = (
    ("open_fraction", "Preflop", "Opening range", "Share of hands opened when first in, before position adjustments."),
    ("late_bonus", "Preflop", "Extra opens in late position", "Added to the opening range on the button, scaled by position."),
    ("push_bb", "Preflop", "Jam-or-fold below (bb)", "With this many big blinds or fewer, playable hands go all-in. 0 turns it off."),
    ("trap", "Preflop", "Slow-play premiums", "How often premium hands just call or check to trap."),
    ("value_equity", "Value", "Value-bet threshold", "Equity needed to bet or raise for value after the flop."),
    ("bet_pot", "Value", "Bet size (share of pot)", "Default bet size as a fraction of the pot."),
    ("realization", "Value", "Equity realization", "How much of its raw equity the policy expects to realize before the river."),
    ("pot_control", "Value", "Pot control", "How often medium-strength hands check instead of betting."),
    ("bluff", "Bluffing", "Pure bluffs", "Base frequency of betting weak hands with no draw."),
    ("semi_bluff", "Bluffing", "Semi-bluffs", "How often draws are bet or raised."),
    ("cbet", "Bluffing", "Continuation bets", "How often the preflop raiser bets the flop."),
    ("call_margin", "Defence", "Calling margin", "Equity above the pot-odds price required to call."),
    ("check_raise", "Defence", "Check-raises", "How often strong hands and draws check-raise."),
    ("protect", "Defence", "Protection bets", "How often vulnerable made hands bet on wet boards."),
)
SWITCHES = (
    ("ranges", "Use estimated opponent ranges (as T05 does for S55)"),
    ("polar", "Polarized river bets"),
    ("adapt", "Adapt to loose or aggressive tables"),
    ("premium_only", "Premium hands only (tight beginner mode)"),
)
STEPS = 1000


def editable_start(sid):
    """The editable strategy a policy opens as, plus the parameter changes on top of it.

    Heuristics and custom strategies open as themselves. A library policy can
    name a base and its changes with an `editable_as` attribute (T05 and T07
    do); any other policy opens as S55.
    """
    s = REGISTRY.get(sid)
    if s is not None and editable(s):
        return sid, {}
    if s is not None and s.policy:
        from pokerlab.library import load
        entry = load().get(s.policy)
        base, overrides = getattr(entry.factory, "editable_as", ("S55", {})) if entry else ("S55", {})
        if base in REGISTRY and editable(REGISTRY[base]):
            return base, dict(overrides)
    return "S55", {}


class Worker(QThread):
    """Runs one long computation off the window thread; `fn(report, stopped)` returns the result."""
    progress = Signal(float, str)
    finished_with = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.stop_requested = False

    def run(self):
        try:
            result = self.fn(lambda f, text="": self.progress.emit(float(f), text), lambda: self.stop_requested)
        except InterruptedError:
            self.failed.emit("Stopped.")
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished_with.emit(result)


class StrategyEditor(QDialog):
    def __init__(self, parent, start, opponents, players=6):
        super().__init__(parent)
        self.setWindowTitle("Strategy editor")
        self.resize(1180, 800)
        self.opponents = [REGISTRY[s] for s in opponents]
        self.players = players
        self.saved = None
        self.worker = None
        self.sliders, self.values, self.switches = {}, {}, {}
        root = QVBoxLayout(self)
        root.setSpacing(12)
        top = QHBoxLayout()
        top.addWidget(label("STRATEGY EDITOR", "tag", wrap=False))
        top.addSpacing(12)
        top.addWidget(label("Start from", "muted", wrap=False))
        self.base = QComboBox()
        self.base.setMinimumWidth(340)
        for sid in ordered_ids():
            if editable(REGISTRY[sid]):
                self.base.addItem(strategy_title(sid), sid)
        top.addWidget(self.base)
        top.addStretch()
        top.addWidget(label("Name", "muted", wrap=False))
        self.name = QLineEdit()
        self.name.setPlaceholderText("My strategy")
        self.name.setMinimumWidth(240)
        top.addWidget(self.name)
        root.addLayout(top)
        body = QHBoxLayout()
        body.setSpacing(14)
        body.addWidget(self.parameter_panel(), 5)
        body.addLayout(self.preview_panel(), 6)
        root.addLayout(body, 1)
        footer = QHBoxLayout()
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self.delete)
        footer.addWidget(self.delete_button)
        footer.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.save_new = QPushButton("Save as new")
        self.save_new.setObjectName("primary")
        self.save_new.clicked.connect(lambda: self.save(new=True))
        self.save_same = QPushButton("Save")
        self.save_same.clicked.connect(lambda: self.save(new=False))
        for b in (cancel, self.save_same, self.save_new):
            footer.addWidget(b)
        root.addLayout(footer)
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(120)
        self.preview_timer.timeout.connect(self.update_preview)
        self.base.currentIndexChanged.connect(self.load_base)
        start_id, overrides = editable_start(start)
        self.base.setCurrentIndex(max(0, self.base.findData(start_id)))
        self.load_base()
        if overrides:
            self.set_values(replace(REGISTRY[start_id], **overrides))

    # ----- layout --------------------------------------------------------------
    def parameter_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        inner.setObjectName("root")
        box = QVBoxLayout(inner)
        box.setContentsMargins(0, 0, 10, 0)
        box.setSpacing(10)
        groups = {}
        for field, group, text, help_text in PARAMETERS:
            if group not in groups:
                grid = QGridLayout()
                grid.setHorizontalSpacing(12)
                grid.setVerticalSpacing(8)
                groups[group] = grid
                box.addWidget(card(label(group.upper(), "tag", wrap=False), grid))
            grid = groups[group]
            row = grid.rowCount()
            name = label(text, wrap=False)
            name.setToolTip(help_text)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, STEPS)
            slider.setToolTip(help_text)
            value = label("", "muted", wrap=False)
            value.setMinimumWidth(52)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            slider.valueChanged.connect(lambda _, f=field: self.slider_moved(f))
            grid.addWidget(name, row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(value, row, 2)
            grid.setColumnStretch(1, 1)
            self.sliders[field], self.values[field] = slider, value
        switches = QVBoxLayout()
        for field, text in SWITCHES:
            check = QCheckBox(text)
            check.toggled.connect(self.changed)
            switches.addWidget(check)
            self.switches[field] = check
        box.addWidget(card(label("SWITCHES", "tag", wrap=False), switches))
        box.addStretch()
        scroll.setWidget(inner)
        return scroll

    def preview_panel(self):
        col = QVBoxLayout()
        col.setSpacing(12)
        head = QHBoxLayout()
        head.addWidget(label("PREVIEW", "tag", wrap=False))
        head.addStretch()
        self.spot = QComboBox()
        for name in PREVIEWS:
            self.spot.addItem(name, name)
        self.spot.setCurrentIndex(1)
        self.spot.currentIndexChanged.connect(self.changed)
        head.addWidget(self.spot)
        self.grid = RangeGrid()
        self.grid.setFixedHeight(13 * 22)
        self.grid.ROW = 22
        self.preview_note = label("", "faint", wrap=False)
        col.addWidget(card(head, self.grid, self.preview_note))
        # Quick test and auto-tune
        tests = QVBoxLayout()
        tests.setSpacing(8)
        table = ", ".join(s.id for s in self.opponents)
        tests.addWidget(label(f"Against the current table ({table}), on identical deals from every seat, "
                              f"compared with the strategy you started from.", "muted"))
        row = QHBoxLayout()
        self.test_button = QPushButton("Quick test · 200 deals")
        self.test_button.clicked.connect(self.quick_test)
        self.tune_button = QPushButton("Auto-tune")
        self.tune_button.setToolTip("Successive halving over the parameters above: 18 candidates in three rounds, "
                                    "then a check on 300 deals no round used")
        self.tune_button.clicked.connect(self.auto_tune)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        for b in (self.test_button, self.tune_button, self.stop_button):
            row.addWidget(b)
        row.addStretch()
        tests.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setVisible(False)
        tests.addWidget(self.bar)
        self.test_note = label("", "muted")
        self.test_note.setMinimumHeight(54)
        self.test_note.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        tests.addWidget(self.test_note)
        col.addWidget(card(label("TEST AND TUNE", "tag", wrap=False), tests))
        col.addStretch()
        return col

    # ----- values --------------------------------------------------------------
    def to_slider(self, field, value):
        lo, hi = SPACE[field]
        return round((min(hi, max(lo, value)) - lo) / (hi - lo) * STEPS)

    def from_slider(self, field):
        lo, hi = SPACE[field]
        return round(lo + (hi - lo) * self.sliders[field].value() / STEPS, 4)

    def set_values(self, strategy):
        for field in self.sliders:
            self.sliders[field].blockSignals(True)
            self.sliders[field].setValue(self.to_slider(field, getattr(strategy, field)))
            self.sliders[field].blockSignals(False)
            self.show_value(field)
        for field, check in self.switches.items():
            check.blockSignals(True)
            check.setChecked(bool(getattr(strategy, field)))
            check.blockSignals(False)
        self.changed()

    def load_base(self, *_):
        sid = self.base.currentData()
        strategy = REGISTRY[sid]
        self.start = strategy
        self.name.setText(strategy.label if sid.startswith("U") else "")
        self.save_same.setVisible(sid.startswith("U"))
        self.delete_button.setVisible(sid.startswith("U"))
        self.set_values(strategy)
        self.test_note.setText("")

    def show_value(self, field):
        value = self.from_slider(field)
        self.values[field].setText(f"{value:.0f} bb" if field == "push_bb" else
                                   f"{value:.2f}" if field in ("bet_pot", "realization", "value_equity", "call_margin")
                                   else f"{value:.0%}")

    def slider_moved(self, field):
        self.show_value(field)
        self.changed()

    def changed(self, *_):
        self.preview_timer.start()

    def draft(self):
        values = {f: self.from_slider(f) for f in self.sliders}
        values.update({f: c.isChecked() for f, c in self.switches.items()})
        return replace(self.start, id="draft", **values)

    def update_preview(self):
        name = self.spot.currentData()
        matrix = draft_matrix(preview_data(name), self.draft())
        self.grid.set_matrix(matrix)
        self.preview_note.setText(f"<span style='color:{KIND['raise']}'>■</span> raise {matrix['raise']:.0%} &nbsp; "
                                  f"<span style='color:{KIND['call']}'>■</span> call {matrix['call']:.0%} &nbsp; "
                                  f"fold {matrix['fold']:.0%}")

    # ----- background work -------------------------------------------------
    def busy(self, on):
        for b in (self.test_button, self.tune_button, self.save_new, self.save_same):
            b.setEnabled(not on)
        self.stop_button.setEnabled(on)
        self.bar.setVisible(on)
        self.bar.setValue(0)

    def run(self, fn, done):
        self.busy(True)
        self.worker = Worker(fn)
        self.worker.progress.connect(lambda f, text: (self.bar.setValue(int(f * 1000)), text and self.test_note.setText(text)))
        self.worker.finished_with.connect(lambda result: (self.busy(False), done(result)))
        self.worker.failed.connect(lambda text: (self.busy(False), self.test_note.setText(text)))
        self.worker.start()

    def stop(self):
        if self.worker is not None:
            self.worker.stop_requested = True

    def quick_test(self, deals=200):
        draft, start = self.draft(), self.start
        field, players = self.opponents, self.players
        seeds = list(range(77_000_000, 77_000_000 + deals))

        def work(report, stopped):
            report(0., f"Playing {deals * players * 2:,} hands…")
            values = evaluate([start, draft], field, players, 100, seeds, stop=stopped,
                              progress=lambda f: report(f))
            return summary(values[1] - values[0])

        def done(result):
            ok = result["bb_per_100"] - result["ci95"] > 0
            bad = result["bb_per_100"] + result["ci95"] < 0
            color = MINT if ok else RED if bad else GOLD
            verdict = "better" if ok else "worse" if bad else "not separable from"
            self.test_note.setText(f"<span style='color:{color}'><b>{result['bb_per_100']:+.1f} ± {result['ci95']:.1f} bb/100</b>"
                                   f"</span> against {start.id} over {result['deals']} deals: {verdict} "
                                   f"{start.id} on these deals. Small tests are noisy; auto-tune checks on fresh deals.")
        self.run(work, done)

    def auto_tune(self):
        draft, field, players = self.draft(), self.opponents, self.players

        def work(report, stopped):
            return tune(draft, field, players, 100, QUICK, 300, seed=63_000_000, workers=1, progress=report, stop=stopped)

        def done(result):
            tuned = result["strategy"]
            self.set_values(tuned)
            held = result["holdout"]
            ok = held["bb_per_100"] - held["ci95"] > 0
            self.test_note.setText(
                f"Loaded the best of {sum(r['candidates'] for r in result['history'])} candidates. On 300 fresh deals it "
                f"scored <b>{held['bb_per_100']:+.1f} ± {held['ci95']:.1f} bb/100</b> against your starting point"
                + (", a real improvement on this table." if ok else
                   ", which is not separable from zero. Keep it only if you like its style."))
        self.run(work, done)

    # ----- saving ----------------------------------------------------------
    def save(self, new=True):
        name = self.name.text().strip() or "My strategy"
        ident = None if new else self.base.currentData()
        self.saved = save_custom(replace(self.draft(), id=self.start.id), name, ident=ident)
        self.accept()

    def delete(self):
        sid = self.base.currentData()
        if not sid.startswith("U"):
            return
        if QMessageBox.question(self, "Delete strategy", f"Delete {strategy_title(sid)}?") == QMessageBox.StandardButton.Yes:
            delete_custom(sid)
            del REGISTRY[sid]
            self.base.removeItem(self.base.currentIndex())

    def closeEvent(self, event):
        self.stop()
        if self.worker is not None:
            self.worker.wait(5000)
        event.accept()

    def reject(self):
        self.stop()
        if self.worker is not None:
            self.worker.wait(5000)
        super().reject()
