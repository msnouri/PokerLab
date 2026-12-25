"""Agent Lab: play cash games or sit and gos, get coached, compare policies,
read opponents and review your decisions later.

The window is drawn with vector painters, so it stays sharp at any size, and
every number comes from `labmodel` (engine state, policy calls, simple facts).
Nothing here reads a screen or touches another application.
"""
from pathlib import Path
import sys
import time

from PySide6.QtCore import Qt, QRectF, QPointF, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QPainter, QPen, QFont, QFontDatabase, QPainterPath, QLinearGradient,
                           QRadialGradient, QKeySequence, QShortcut, QBrush)
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
                               QHBoxLayout, QGridLayout, QFrame, QComboBox, QSpinBox, QSlider, QPlainTextEdit,
                               QSizePolicy, QToolTip, QButtonGroup, QScrollArea, QCheckBox, QDialog, QDialogButtonBox,
                               QToolButton, QMenu)

from .labmodel import (LabTable, Coach, REGISTRY, DEPTHS, STREETS, RANDOM, PRESETS, TABLE_SIZES, DEFAULT_LINEUP, SPEED_NAMES,
                       bet_presets, strategy_title, ordered_ids, is_slow, refresh_custom, value_rows,
                       exploits, grade, policy_share)
from .sessions import decision_loss
from pokerlab.tournament import SPEEDS

BG, PANEL, LINE = "#0b1319", "#111d25", "#263843"
TEXT, MUTED, FAINT = "#dfe9ec", "#8ea6b1", "#5c7480"
MINT, GOLD, RED, BLUE = "#7fd1b5", "#efce8b", "#ef6b6b", "#6fb1ef"
FELT_A, FELT_B = "#1b5a50", "#0f3a36"
KIND = {"raise": "#e9b04c", "call": "#57b894", "fold": "#31424d"}
SUIT_GLYPH = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
TWO_COLOR = {"s": "#17232a", "c": "#17232a", "h": "#d21f2b", "d": "#d21f2b"}
FOUR_COLOR = {"s": "#17232a", "h": "#d21f2b", "d": "#1f6fd2", "c": "#1d8a4a"}
ORDINAL = {1: "1st", 2: "2nd", 3: "3rd"}

STYLE = f"""
QMainWindow, QDialog, QWidget#root {{ background: {BG}; }}
QWidget {{ color: {TEXT}; font-size: 13px; }}
QLabel#brand {{ font-size: 19px; font-weight: 700; letter-spacing: 2px; }}
QLabel#tag {{ color: {MINT}; font-size: 10px; font-weight: 700; letter-spacing: 2px; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#faint {{ color: {FAINT}; font-size: 11px; }}
QLabel#action {{ color: {GOLD}; font-size: 26px; font-weight: 700; }}
QLabel#stat {{ font-size: 19px; font-weight: 600; }}
QLabel#verdict {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 8px; padding: 7px 12px; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 12px; }}
QPushButton, QToolButton {{ background: #1c2d38; border: 1px solid #334a58; border-radius: 8px; padding: 9px 14px; font-weight: 600; }}
QPushButton:hover, QToolButton:hover {{ background: #263d4b; }}
QPushButton:disabled {{ color: #566b76; background: #131f27; border-color: #223039; }}
QToolButton::menu-indicator {{ image: none; }}
QPushButton#fold {{ border-color: #6b3a3f; }} QPushButton#fold:hover {{ background: #4a2a2f; }}
QPushButton#call {{ border-color: #2f6d5a; }} QPushButton#call:hover {{ background: #214a3e; }}
QPushButton#raise {{ border-color: #8a6a2c; }} QPushButton#raise:hover {{ background: #5a4520; }}
QPushButton#primary {{ background: {MINT}; color: #0c231c; border-color: {MINT}; }}
QPushButton#primary:hover {{ background: #a2e3cc; }}
QPushButton#primary:disabled {{ background: #17272b; color: #5d7a78; border-color: #27393d; }}
QPushButton#chip {{ padding: 5px 10px; border-radius: 12px; font-size: 12px; }}
QPushButton#seg {{ border-radius: 0; padding: 7px 14px; border-right: 0; }}
QPushButton#seg:checked {{ background: #24463f; color: #c8f0e0; border-color: #3b7566; }}
QPushButton#x {{ padding: 0 6px; border: 0; background: transparent; color: {FAINT}; }}
QPushButton#x:hover {{ color: {RED}; }}
QComboBox, QSpinBox, QPlainTextEdit, QLineEdit {{ background: #0d1820; border: 1px solid #2c404d; border-radius: 7px; padding: 6px 8px; }}
QComboBox QAbstractItemView {{ background: #0f1b23; selection-background-color: #24463f; border: 1px solid #2c404d; }}
QMenu {{ background: #0f1b23; border: 1px solid #2c404d; padding: 4px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 5px; }}
QMenu::item:selected {{ background: #24463f; }}
QSlider::groove:horizontal {{ height: 4px; background: #24343f; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {GOLD}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 16px; margin: -6px 0; border-radius: 8px; background: {GOLD}; }}
QScrollArea {{ border: 0; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: #2f4552; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QToolTip {{ background: #1c2f3a; color: white; padding: 5px; border: 1px solid #47636f; }}
QTableWidget {{ background: #0d1820; border: 1px solid #2c404d; border-radius: 8px; gridline-color: #1d2c36; }}
QHeaderView::section {{ background: #111d25; color: {MUTED}; border: 0; padding: 6px; font-size: 11px; font-weight: 700; }}
QTableWidget::item:selected {{ background: #24463f; }}
QProgressBar {{ background: #0d1820; border: 1px solid #2c404d; border-radius: 6px; height: 10px; text-align: center; }}
QProgressBar::chunk {{ background: {MINT}; border-radius: 5px; }}
"""


def ui_font(size, bold=False):
    f = QFont(QApplication.font())
    f.setPixelSize(max(1, int(size)))
    f.setBold(bold)
    return f


def suit_font(size):
    f = QFont("DejaVu Sans")
    f.setPixelSize(max(1, int(size)))
    return f


def ordinal(n):
    return ORDINAL.get(n, f"{n}th")


def draw_card(p, rect, card, colors, dim=False):
    """A face-up card, or a back when `card` is None."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if dim:
        p.setOpacity(.45)
    r = min(rect.width(), rect.height()) * .1
    if card is None:
        p.setPen(QPen(QColor("#3b6a72"), 1.2))
        p.setBrush(QColor("#1d3f49"))
        p.drawRoundedRect(rect, r, r)
        inner = rect.adjusted(rect.width() * .14, rect.height() * .1, -rect.width() * .14, -rect.height() * .1)
        p.setPen(QPen(QColor("#2f5a63"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(inner, r * .6, r * .6)
    else:
        p.setPen(QPen(QColor("#c9d1d0"), 1))
        p.setBrush(QColor("#fbfbf8"))
        p.drawRoundedRect(rect, r, r)
        color = QColor(colors[card[1]])
        p.setPen(color)
        p.setFont(ui_font(rect.height() * .40, True))
        p.drawText(QRectF(rect.x(), rect.y() + rect.height() * .02, rect.width(), rect.height() * .5),
                   Qt.AlignmentFlag.AlignCenter, "10" if card[0] == "T" else card[0])
        p.setFont(suit_font(rect.height() * .42))
        p.drawText(QRectF(rect.x(), rect.y() + rect.height() * .46, rect.width(), rect.height() * .5),
                   Qt.AlignmentFlag.AlignCenter, SUIT_GLYPH[card[1]])
    p.restore()


def hud_line(h):
    """Compact on-table read: VPIP / PFR, aggression and hands seen."""
    if not h or not h["hands"]:
        return "no reads yet"
    show = lambda v: "–" if v is None else str(v)
    af = "–" if h["aggression"] is None else f"{h['aggression']:.1f}"
    return f"{show(h['vpip'])}/{show(h['pfr'])} · AF {af} · {h['hands']}h"


def hud_tip(name, strategy, h):
    if not h:
        return name
    lines = [f"<b>{name}</b>" + (f" · {strategy}" if strategy else ""), f"{h['hands']} hands observed"]
    labels = (("vpip", "Voluntarily put money in"), ("pfr", "Raised preflop"), ("three_bet", "3-bet when facing one raise"),
              ("fold_to_three", "Folded to a 3-bet after opening"), ("cbet", "Bet the flop after raising preflop"),
              ("fold_to_bet", "Folded to a flop bet"), ("wtsd", "Went to showdown after seeing the flop"),
              ("won_at_showdown", "Won at showdown"))
    for key, text in labels:
        value = h[key]
        lines.append(f"{text}: {'not seen yet' if value is None else str(value) + '%'}")
    af = h["aggression"]
    lines.append(f"Aggression (bets and raises per call after the flop): {'not seen yet' if af is None else af}")
    return "<br>".join(lines)


class TableView(QWidget):
    """The felt. Logical canvas 1000 x 600, scaled to fit. Click a player to read their range."""
    # Chairs clockwise from the hero's, then the middle of the left and right side for four players.
    SPOTS = [(500, 548), (118, 420), (118, 176), (500, 62), (882, 176), (882, 420), (118, 298), (882, 298)]
    CHAIRS = {2: (0, 3), 3: (0, 2, 4), 4: (0, 6, 3, 7), 5: (0, 1, 2, 4, 5), 6: (0, 1, 2, 3, 4, 5)}
    # Per chair: centre of the opponent's cards, chip position, action-pill top-left.
    CARDS = [None, (246, 404), (246, 200), (446, 136), (754, 200), (754, 404), (246, 298), (754, 298)]
    BETS = [(628, 462), (262, 352), (262, 250), (540, 136), (700, 250), (700, 352), (262, 348), (700, 348)]
    PILLS = [(300, 538), (66, 466), (66, 112), (600, 40), (830, 112), (830, 466), (66, 344), (830, 344)]
    seatClicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(560, 340)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.view = None
        self.colors = TWO_COLOR
        self.reveal = True
        self.show_hud = True
        self.focus = None          # player index whose range is shown
        self.plates = {}           # player index -> plate rect in logical units

    def set_view(self, view):
        self.view = view
        self.update()

    def _transform(self):
        scale = min(self.width() / 1000, self.height() / 600)
        return scale, (self.width() - 1000 * scale) / 2, (self.height() - 600 * scale) / 2

    def _logical(self, pos):
        scale, dx, dy = self._transform()
        return QPointF((pos.x() - dx) / scale, (pos.y() - dy) / scale)

    def _player_at(self, pos):
        point = self._logical(pos)
        for player, rect in self.plates.items():
            if rect.contains(point):
                return player
        return None

    def mousePressEvent(self, event):
        player = self._player_at(event.position())
        if player is not None:
            self.seatClicked.emit(player)

    def mouseMoveEvent(self, event):
        player = self._player_at(event.position())
        if player is None or not self.view or player == 0:
            QToolTip.hideText()
            return
        r = self.view["roster"][player]
        QToolTip.showText(event.globalPosition().toPoint(),
                          hud_tip(r["name"], r["strategy"] if self.reveal else None, r["hud"]) +
                          "<br><i>Click to see their estimated range</i>", self)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        scale, dx, dy = self._transform()
        p.translate(dx, dy)
        p.scale(scale, scale)
        self.paint_felt(p)
        if self.view:
            self.paint_hand(p, self.view)

    def paint_felt(self, p):
        rail = QRectF(96, 84, 808, 420)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#17252d"))
        p.drawRoundedRect(rail, 205, 205)
        felt = rail.adjusted(16, 16, -16, -16)
        g = QRadialGradient(felt.center(), 420)
        g.setColorAt(0, QColor(FELT_A))
        g.setColorAt(1, QColor(FELT_B))
        p.setBrush(QBrush(g))
        p.setPen(QPen(QColor("#2a6b60"), 1.5))
        p.drawRoundedRect(felt, 190, 190)
        p.setPen(QPen(QColor(255, 255, 255, 18), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(felt.adjusted(18, 18, -18, -18), 172, 172)

    def pill(self, p, rect, text, fill, ink, size=11):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(fill))
        p.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
        p.setPen(QColor(ink))
        p.setFont(ui_font(size, True))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def paint_hand(self, p, v):
        chairs = self.CHAIRS[v["chairs"]]
        bb = v["bb"]
        units = lambda chips: f"{chips / bb:.1f}".rstrip("0").rstrip(".")
        t = v.get("tournament")
        self.plates = {}
        # Tournament header
        if t:
            sb, big = t["blinds"]
            self.pill(p, QRectF(14, 10, 286, 24), f"LEVEL {t['level']} · {sb}/{big} · next {t['next'][0]}/{t['next'][1]} "
                      f"in {t['hands_left']}", "#152a2f", MINT, 11)
            pays = "/".join(f"{x:.0%}" for x in t["payouts"])
            self.pill(p, QRectF(700, 10, 286, 24), f"{t['players_left']} OF {t['entrants']} LEFT · PAYS {pays}",
                      "#152a2f", GOLD, 11)
        # Pot and board
        p.setPen(QColor(255, 255, 255, 120))
        p.setFont(ui_font(11, True))
        street = STREETS[v["street"]].upper() if not v["done"] else "HAND COMPLETE"
        p.drawText(QRectF(300, 160, 400, 16), Qt.AlignmentFlag.AlignCenter, f"{street}  ·  POT")
        p.setPen(QColor(GOLD))
        p.setFont(ui_font(30, True))
        p.drawText(QRectF(300, 176, 400, 40), Qt.AlignmentFlag.AlignCenter, f"{units(v['pot'])} bb")
        for j in range(5):
            rect = QRectF(336 + j * 67, 226, 60, 84)
            if j < len(v["board"]):
                draw_card(p, rect, v["board"][j], self.colors)
            else:
                p.setPen(QPen(QColor(255, 255, 255, 26), 1, Qt.PenStyle.DashLine))
                p.setBrush(QColor(0, 0, 0, 22))
                p.drawRoundedRect(rect, 6, 6)
        # Chairs, starting from the hero's and going clockwise
        for player, spot in enumerate(chairs):
            x, y = self.SPOTS[spot]
            roster = v["roster"][player]
            seat = v["order"][player]
            plate = QRectF(x - 88, y - 28, 176, 56)
            self.plates[player] = plate
            if seat is None:
                p.setOpacity(.55)
                p.setPen(QPen(QColor("#2a3a44"), 1.2, Qt.PenStyle.DashLine))
                p.setBrush(QColor("#0f191f"))
                p.drawRoundedRect(plate, 14, 14)
                p.setPen(QColor(MUTED))
                p.setFont(ui_font(12, True))
                p.drawText(plate.adjusted(12, 6, -12, -28), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                           roster["name"])
                p.setFont(ui_font(13, True))
                place = roster["place"]
                p.drawText(plate.adjusted(12, 26, -12, -4), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                           f"Out · {ordinal(place)}" if place else "Out")
                p.setOpacity(1)
                continue
            mine, live = seat == v["hero"], v["active"][seat]
            toward = QPointF(*(self.CARDS[spot] or (x, y)))
            turn = mine and v["pending"]
            focused = self.focus == player and not mine
            p.setOpacity(1 if live or v["done"] else .5)
            border = GOLD if turn else MINT if focused else "#35505c"
            p.setPen(QPen(QColor(border), 2.2 if (turn or focused) else 1.2))
            p.setBrush(QColor("#1f3642" if mine else "#173039" if focused else "#132129"))
            p.drawRoundedRect(plate, 14, 14)
            badge = QRectF(plate.x() + 10, plate.y() + 9, 44, 18)
            button = v["positions"][seat].startswith("BTN")
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(GOLD if button else "#2b4450"))
            p.drawRoundedRect(badge, 9, 9)
            p.setPen(QColor("#1b1a12" if button else "#b9cdd4"))
            p.setFont(ui_font(10, True))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, v["positions"][seat].replace("BTN/SB", "BTN"))
            p.setPen(QColor(TEXT if mine else "#b7c9d0"))
            p.setFont(ui_font(12, True))
            p.drawText(QRectF(badge.right() + 8, plate.y() + 8, 66, 20),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "YOU" if mine else v["names"][seat])
            if not mine:
                p.setPen(QColor(MINT if self.reveal else FAINT))
                p.setFont(ui_font(10, True))
                p.drawText(QRectF(plate.right() - 46, plate.y() + 8, 38, 20),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                           v["strategies"][seat] if self.reveal else "???")
            p.setPen(QColor("#ffffff"))
            p.setFont(ui_font(17, True))
            p.drawText(QRectF(plate.x() + 12, plate.y() + 28, 110, 24),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, f"{units(v['stacks'][seat])} bb")
            if v["done"] and v["deltas"][seat]:
                d = v["deltas"][seat]
                p.setPen(QColor(MINT if d > 0 else RED))
                p.setFont(ui_font(13, True))
                p.drawText(QRectF(plate.right() - 82, plate.y() + 28, 72, 24),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{d:+.1f}")
            elif t and not mine and t["icm"].get(player) is not None:
                p.setPen(QColor(FAINT))
                p.setFont(ui_font(11, True))
                p.drawText(QRectF(plate.right() - 82, plate.y() + 28, 72, 24),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{t['icm'][player]:.0%} $")
            p.setOpacity(1)
            # Opponent reads under each plate
            if not mine and self.show_hud:
                hud = QRectF(plate.x() + 14, plate.bottom() + 3, plate.width() - 28, 16)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(8, 16, 20, 170))
                p.drawRoundedRect(hud, 8, 8)
                p.setPen(QColor(MUTED))
                p.setFont(ui_font(10, True))
                p.drawText(hud, Qt.AlignmentFlag.AlignCenter, hud_line(roster["hud"]))
            # Cards
            if mine:
                for k, card in enumerate(v["hole"]):
                    draw_card(p, QRectF(x - 74 + k * 76, y - 132, 72, 100), card, self.colors, dim=not live)
            elif seat in v["shown"]:
                for k, card in enumerate(v["shown"][seat]):
                    draw_card(p, QRectF(toward.x() - 45 + k * 46, toward.y() - 30, 42, 59), card, self.colors)
            elif live and not v["done"]:
                for k in range(2):
                    draw_card(p, QRectF(toward.x() - 30 + k * 22, toward.y() - 24, 30, 42), None, self.colors)
            # Chips committed this street
            if v["bets"][seat]:
                pos = QPointF(*self.BETS[spot])
                p.setPen(QPen(QColor("#6b5320"), 1))
                p.setBrush(QColor(GOLD))
                p.drawEllipse(pos, 7, 7)
                p.setPen(QColor("#f4e3b8"))
                p.setFont(ui_font(13, True))
                p.drawText(QRectF(pos.x() + 12, pos.y() - 10, 90, 20),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, units(v["bets"][seat]))
            # Last action on this street
            last = v["last_action"].get(seat)
            if last and (last["street"] == v["street"] or last["kind"] == "fold") and not v["done"]:
                pill = QRectF(*self.PILLS[spot], 104, 20)
                c = QColor(KIND[last["kind"]])
                c.setAlpha(60 if last["kind"] == "fold" else 215)
                self.pill(p, pill, last["text"], c, "#10181c" if last["kind"] != "fold" else MUTED)
        if t and t["over"]:
            self.paint_result(p, t)

    def paint_result(self, p, t):
        place, prize = t["hero_place"], t["hero_prize"] or 0.
        box = QRectF(300, 150, 400, 170)
        p.setPen(QPen(QColor(GOLD if place == 1 else MINT if prize else "#46606c"), 2))
        p.setBrush(QColor(11, 19, 25, 235))
        p.drawRoundedRect(box, 18, 18)
        p.setPen(QColor(MINT))
        p.setFont(ui_font(11, True))
        p.drawText(box.adjusted(0, 18, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, "TOURNAMENT OVER")
        p.setPen(QColor(GOLD if place == 1 else TEXT))
        p.setFont(ui_font(34, True))
        title = "You won!" if place == 1 else f"{ordinal(place)} of {t['entrants']}"
        p.drawText(box.adjusted(0, 40, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, title)
        p.setPen(QColor(MUTED))
        p.setFont(ui_font(14, True))
        p.drawText(box.adjusted(0, 92, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                   f"{prize:.0%} of the prize pool")
        p.setFont(ui_font(12))
        p.drawText(box.adjusted(0, 124, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                   "Space starts a new tournament")


class RangeGrid(QWidget):
    """13 x 13 starting-hand matrix: a policy's raise / call / fold split, or an opponent's estimated range."""
    ROW = 18

    def __init__(self):
        super().__init__()
        self.matrix = None
        self.heat = None
        self.hero = None
        self.stale = False
        self.empty = ""
        self.setMouseTracking(True)
        self.setFixedHeight(13 * self.ROW)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_matrix(self, matrix, hero=None, stale=False, empty="Ranges appear on your first\npreflop decision."):
        self.matrix, self.heat, self.hero, self.stale, self.empty = matrix, None, hero, stale, empty
        self.update()

    def set_heat(self, grid, hero=None):
        """`grid` is 13 x 13 weights between 0 and 1 (share of each hand the range keeps)."""
        self.matrix, self.heat, self.hero, self.stale = None, grid, hero, False
        self.update()

    def cell(self):
        return self.width() / 13

    def paintEvent(self, event):
        from .labmodel import RANKS
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        size, high = self.cell(), self.ROW
        if not self.matrix and not self.heat:
            p.setPen(QColor(FAINT))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.empty)
            return
        if self.stale:
            p.setOpacity(.55)
        p.setFont(ui_font(10, True))
        low, high_color = QColor("#17242c"), QColor(MINT)
        for i in range(13):
            for j in range(13):
                r = QRectF(j * size + .5, i * high + .5, size - 1, high - 1)
                name = RANKS[i] * 2 if i == j else (RANKS[i] + RANKS[j] + "s" if i < j else RANKS[j] + RANKS[i] + "o")
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(low)
                p.drawRect(r)
                if self.heat is not None:
                    w = self.heat[i][j]
                    if w > .01:
                        t = w ** .55          # lift the middle so partly kept hands stay readable
                        c = QColor(low)
                        c.setRedF(low.redF() + (high_color.redF() - low.redF()) * t)
                        c.setGreenF(low.greenF() + (high_color.greenF() - low.greenF()) * t)
                        c.setBlueF(low.blueF() + (high_color.blueF() - low.blueF()) * t)
                        p.setBrush(c)
                        p.drawRect(r)
                    played = w > .55
                else:
                    rows = self.matrix["cells"]
                    if i >= len(rows):
                        continue
                    c = rows[i][j]
                    w1 = r.width() * c["raise"]
                    if w1:
                        p.setBrush(QColor(KIND["raise"]))
                        p.drawRect(QRectF(r.x(), r.y(), w1, r.height()))
                    w2 = r.width() * c["call"]
                    if w2:
                        p.setBrush(QColor(KIND["call"]))
                        p.drawRect(QRectF(r.x() + w1, r.y(), w2, r.height()))
                    played = c["raise"] + c["call"] > .5
                p.setPen(QColor("#10181c" if played else "#6d8590"))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, name)
                if name == self.hero:
                    p.setPen(QPen(QColor("#ffffff"), 2))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRect(r.adjusted(.5, .5, -.5, -.5))

    def mouseMoveEvent(self, event):
        j = int(event.position().x() // self.cell())
        i = int(event.position().y() // self.ROW)
        if not 0 <= i < 13 or not 0 <= j < 13:
            return
        if self.heat is not None:
            from .labmodel import RANKS
            name = RANKS[i] * 2 if i == j else (RANKS[i] + RANKS[j] + "s" if i < j else RANKS[j] + RANKS[i] + "o")
            QToolTip.showText(event.globalPosition().toPoint(),
                              f"{name}   kept {self.heat[i][j]:.0%} as likely as their likeliest hand", self)
        elif self.matrix and i < len(self.matrix["cells"]):
            c = self.matrix["cells"][i][j]
            if c.get("note"):
                QToolTip.showText(event.globalPosition().toPoint(), f"{c['hand']}   {c['note']}", self)
                return
            QToolTip.showText(event.globalPosition().toPoint(),
                              f"{c['hand']}   raise {c['raise']:.0%} · call {c['call']:.0%} · fold {c['fold']:.0%}", self)


class EquityGauge(QWidget):
    """Equity bar with markers for the price: chips (gold) and, in tournaments, ICM (blue).
    When ranges are known the bar is equity against them and a tick marks equity against random hands."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(40)
        self.equity = self.need = self.random = self.icm = None

    def set_values(self, equity, need, random_equity=None, icm_need=None):
        self.equity, self.need, self.random, self.icm = equity, need, random_equity, icm_need
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        bar = QRectF(0, 18, self.width(), 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1d2c36"))
        p.drawRoundedRect(bar, 4, 4)
        p.setFont(ui_font(11))
        if self.equity is None:
            return
        target = self.icm if self.icm is not None else (self.need or 0)
        good = self.equity >= target
        g = QLinearGradient(0, 0, self.width(), 0)
        g.setColorAt(0, QColor("#3f8f79" if good else "#8a4a4a"))
        g.setColorAt(1, QColor(MINT if good else RED))
        p.setBrush(QBrush(g))
        p.drawRoundedRect(QRectF(0, 18, self.width() * self.equity, 8), 4, 4)
        p.setPen(QColor(TEXT))
        label = f"vs ranges {self.equity:.0%}" if self.random is not None else f"Equity {self.equity:.0%}"
        if self.random is not None:
            label += f" · vs random {self.random:.0%}"
            x = self.width() * self.random
            p.setPen(QPen(QColor(255, 255, 255, 140), 1.5))
            p.drawLine(QPointF(x, 16), QPointF(x, 28))
            p.setPen(QColor(TEXT))
        p.drawText(QRectF(0, 0, self.width(), 16), Qt.AlignmentFlag.AlignLeft, label)
        right = []
        if self.need:
            x = self.width() * self.need
            p.setPen(QPen(QColor(GOLD), 2))
            p.drawLine(QPointF(x, 13), QPointF(x, 31))
            right.append((f"needs {self.need:.0%}", GOLD))
        if self.icm is not None:
            x = self.width() * self.icm
            p.setPen(QPen(QColor(BLUE), 2))
            p.drawLine(QPointF(x, 13), QPointF(x, 31))
            right.insert(0, (f"ICM {self.icm:.0%}", BLUE))
        x = self.width()
        for text, color in reversed(right):
            width = p.fontMetrics().horizontalAdvance(text)
            p.setPen(QColor(color))
            p.drawText(QRectF(x - width, 0, width, 16), Qt.AlignmentFlag.AlignRight, text)
            x -= width + 10


class ValueChart(QWidget):
    """What each action is worth, for policies that say so: bars from a zero line, best first.

    The actions the policy takes are drawn brighter than the ones it leaves out, with how often it takes them.
    The longest bar never stands for less than a big blind or 1% of the prizes, so small differences look small.
    """
    ROW = 19
    LEAST = {"bb": 1., "prize": .01}

    def __init__(self):
        super().__init__()
        self.setFixedHeight(5 * self.ROW + 1)
        self.rows = []

    def set_rows(self, rows):
        self.rows = rows
        self.setToolTip("What each action wins on average from here on, compared with folding, learned from simulated "
                        "hands. On average they run a few tenths of a big blind high.\n"
                        "T10 assumes sound play afterwards, and plays T12's mix without the actions that are clearly "
                        "worse than the best one.\nT11 counts on outplaying the table and takes the best action." if rows else "")
        self.update()

    def paintEvent(self, event):
        if not self.rows:
            return
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        name, left, right = 114, 152, 74
        room = self.width() - left - right - 8
        low = min(0., min(r["value"] for r in self.rows))
        high = max(0., max(r["value"] for r in self.rows))
        span = max(high - low, self.LEAST[self.rows[0]["unit"]])
        zero = left + room * -low / span
        p.setPen(QPen(QColor("#33454f"), 1))
        p.drawLine(QPointF(zero, 1), QPointF(zero, len(self.rows) * self.ROW - 3))
        for k, r in enumerate(self.rows):
            y = k * self.ROW
            taken = r["share"] > 0
            p.setFont(ui_font(12, taken))
            p.setPen(QColor(TEXT if taken else MUTED))
            p.drawText(QRectF(0, y, name, self.ROW - 2), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, r["title"])
            if 0 < r["share"] < .995:
                p.setFont(ui_font(11))
                p.setPen(QColor(MUTED))
                p.drawText(QRectF(name, y, left - name - 8, self.ROW - 2),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"{r['share']:.0%}")
            x = left + room * (r["value"] - low) / span
            bar = QRectF(min(zero, x), y + 4, max(1.5, abs(x - zero)), self.ROW - 10)
            color = QColor(MINT if r["value"] >= 0 else RED)
            color.setAlpha(255 if taken else 130)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(bar, 2, 2)
            p.setFont(ui_font(12, taken))
            p.setPen(QColor(TEXT if taken else MUTED))
            p.drawText(QRectF(self.width() - right, y, right, self.ROW - 2),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, r["text"])


class MixBar(QWidget):
    """A policy's action mix when it reports one."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(10)
        self.parts = []

    def set_parts(self, parts):
        self.parts = parts
        self.setVisible(bool(parts))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 5, 5)
        p.setClipPath(path)
        x = 0.
        for kind, share in self.parts:
            w = self.width() * share
            p.fillRect(QRectF(x, 0, w, self.height()), QColor(KIND[kind] if kind != "fold" else "#3b4d58"))
            x += w


class Sparkline(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(40)
        self.series = [0.]

    def set_series(self, series):
        self.series = series
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        lo, hi = min(self.series), max(self.series)
        span = max(1., hi - lo)
        y = lambda v: 4 + (h - 8) * (1 - (v - lo) / span)
        p.setPen(QPen(QColor("#2a3b46"), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(0, y(0)), QPointF(w, y(0)))
        if len(self.series) < 2:
            return
        step = w / (len(self.series) - 1)
        path = QPainterPath(QPointF(0, y(self.series[0])))
        for k, v in enumerate(self.series[1:], 1):
            path.lineTo(k * step, y(v))
        p.setPen(QPen(QColor(MINT if self.series[-1] >= 0 else RED), 2))
        p.drawPath(path)


def label(text="", name=None, wrap=True):
    w = QLabel(text)
    w.setWordWrap(wrap)
    if name:
        w.setObjectName(name)
    return w


def card(*widgets, spacing=8):
    frame = QFrame()
    frame.setObjectName("card")
    box = QVBoxLayout(frame)
    box.setContentsMargins(16, 10, 16, 10)
    box.setSpacing(spacing)
    for w in widgets:
        box.addLayout(w) if not isinstance(w, QWidget) else box.addWidget(w)
    return frame


def fill_strategies(combo, first=None, random_choice=False):
    """Fill a combo with every policy, built-in and custom, keeping the current choice."""
    current = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    if random_choice:
        combo.addItem("Random — drawn when the table opens", RANDOM)
    ids = ordered_ids()
    if first:
        ids = [first] + [s for s in ids if s != first]
    for sid in ids:
        combo.addItem(strategy_title(sid), sid)
        combo.setItemData(combo.count() - 1, REGISTRY[sid].source, Qt.ItemDataRole.ToolTipRole)
    index = combo.findData(current)
    combo.setCurrentIndex(index if index >= 0 else 0)
    combo.blockSignals(False)


class OpponentsDialog(QDialog):
    """Choose who sits at the table: a policy per seat, or a random one."""

    def __init__(self, parent, spec, reveal, carry, players=6):
        super().__init__(parent)
        self.setWindowTitle("Opponents")
        self.setMinimumWidth(520)
        box = QVBoxLayout(self)
        box.setSpacing(10)
        box.addWidget(label("WHO SITS AT THE TABLE", "tag", wrap=False))
        note = label("Pick a policy for each seat, or Random to draw one when the table opens.\n"
                     "Smaller tables use the first seats.", "muted")
        note.setMinimumHeight(38)
        box.addWidget(note)
        row = QHBoxLayout()
        row.addWidget(label("Preset", "muted", wrap=False))
        self.preset = QComboBox()
        self.preset.addItem("Custom", None)
        for name in PRESETS:
            self.preset.addItem(name, name)
        self.preset.activated.connect(self.apply_preset)
        row.addWidget(self.preset, 1)
        box.addLayout(row)
        self.seats = []
        for k in range(5):
            combo = QComboBox()
            combo.setMaxVisibleItems(22)
            fill_strategies(combo, random_choice=True)
            combo.activated.connect(lambda *_: self.preset.setCurrentIndex(0))
            combo.setEnabled(k < players - 1)
            line = QHBoxLayout()
            line.addWidget(label(f"Seat {k + 2}", "muted", wrap=False))
            line.addWidget(combo, 1)
            box.addLayout(line)
            self.seats.append(combo)
        self.set_spec(spec)
        self.reveal = QCheckBox("Show each opponent's policy on the table")
        self.reveal.setChecked(reveal)
        self.carry = QCheckBox("Cash games: stacks carry over between hands (a busted player rebuys)")
        self.carry.setChecked(carry)
        box.addWidget(self.reveal)
        box.addWidget(self.carry)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Start new table")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box.addWidget(buttons)

    def set_spec(self, spec):
        for combo, sid in zip(self.seats, spec):
            combo.setCurrentIndex(max(0, combo.findData(sid)))

    def apply_preset(self, *_):
        name = self.preset.currentData()
        if name:
            self.set_spec(PRESETS[name])

    def spec(self):
        return [combo.currentData() for combo in self.seats]


class LabWindow(QMainWindow):
    MODES = (("coach", "Coach"), ("quiz", "Quiz"), ("watch", "Watch"))

    def __init__(self, seed=None, store=None):
        super().__init__()
        self.setWindowTitle("PokerLab — Agent Lab")
        self.resize(1480, 940)
        self.seed = seed
        refresh_custom()
        self.coach = Coach(seed)
        self.opponents = list(DEFAULT_LINEUP)      # five entries; smaller tables use the first ones
        self.carry = True
        self.mode = "coach"
        self.advice = None
        self.pinned = ["T12", "T07", "S55", "T04"]
        self.last_matrix = None
        self.matrix_job = None
        self.focus = None
        self.review_window = None
        self.store = store
        self.session = None
        self.saved_hand = None
        self.timer = QTimer(self)
        self.timer.setInterval(260)
        self.timer.timeout.connect(self.watch_step)
        self.matrix_timer = QTimer(self)
        self.matrix_timer.setInterval(0)
        self.matrix_timer.timeout.connect(self.matrix_step)
        for sid in self.pinned:          # load policy assets before the first decision is timed
            self.coach.agent(sid)
        self.build()
        self.shortcuts()
        self.table = None
        self.new_table()

    # ----- construction ---------------------------------------------------
    def build(self):
        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(20, 14, 20, 12)
        outer.setSpacing(12)
        outer.addLayout(self.top_bar())
        body = QHBoxLayout()
        body.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(10)
        self.felt = TableView()
        self.felt.seatClicked.connect(self.seat_clicked)
        left.addWidget(self.felt, 1)
        self.verdict = label("", "verdict")
        self.verdict.setVisible(False)
        left.addWidget(self.verdict)
        left.addLayout(self.action_bar())
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(96)
        left.addWidget(self.log)
        body.addLayout(left, 1)
        body.addWidget(self.side_panel())
        outer.addLayout(body, 1)
        self.status = label("", "faint", wrap=False)
        outer.addWidget(self.status)
        self.setCentralWidget(root)

    def top_bar(self):
        bar = QHBoxLayout()
        bar.setSpacing(10)
        bar.addWidget(label("POKERLAB", "brand", wrap=False))
        bar.addWidget(label("AGENT LAB", "tag", wrap=False))
        bar.addSpacing(14)
        self.segments = QButtonGroup(self)
        for k, (key, title) in enumerate(self.MODES):
            b = QPushButton(title)
            b.setObjectName("seg")
            b.setCheckable(True)
            b.setChecked(key == self.mode)
            b.setToolTip({"coach": "See the policy's move before you act",
                          "quiz": "Act first; the policy's move is revealed afterwards",
                          "watch": "The policy plays your seat"}[key])
            b.clicked.connect(lambda _, key=key: self.set_mode(key))
            self.segments.addButton(b, k)
            bar.addWidget(b)
            if k:
                bar.setSpacing(0)
        bar.setSpacing(10)
        bar.addStretch()
        self.format = QComboBox()
        self.format.addItem("Cash game", "cash")
        self.format.addItem("Sit and go", "sng")
        self.players = QComboBox()
        for n, name in TABLE_SIZES.items():
            self.players.addItem(name, n)
        self.depth = QComboBox()
        for d in DEPTHS:
            self.depth.addItem(f"{d} bb deep", d)
        self.depth.setCurrentIndex(self.depth.findData(100))
        self.speed = QComboBox()
        for key in SPEEDS:
            hands, chips = SPEEDS[key]
            self.speed.addItem(f"{SPEED_NAMES[key]} · {hands} hands/level", key)
            self.speed.setItemData(self.speed.count() - 1, f"Start with {chips} chips at 10/20; blinds rise every {hands} hands",
                                   Qt.ItemDataRole.ToolTipRole)
        self.speed.setCurrentIndex(self.speed.findData("turbo"))
        self.speed.setVisible(False)
        for combo in (self.format, self.players, self.depth, self.speed):
            combo.currentIndexChanged.connect(self.new_table)
        self.rivals = QPushButton("Opponents…")
        self.rivals.setToolTip("Choose each opponent's policy, or seat random ones")
        self.rivals.clicked.connect(self.choose_opponents)
        self.review_button = QPushButton("Review")
        self.review_button.setToolTip("Your saved sessions: leaks by position and street, and the spots you played differently")
        self.review_button.clicked.connect(self.open_review)
        self.screen_button = QPushButton('Screen recording ↗')
        self.screen_button.setToolTip('Open local Mac / Linux capture and MP4 recording')
        self.screen_button.clicked.connect(self.open_screen)
        self.more = QToolButton()
        self.more.setText("View ▾")
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.more)
        self.four = QAction("4-colour deck", self, checkable=True)
        self.four.toggled.connect(self.deck_changed)
        self.hud_toggle = QAction("Opponent reads under each player", self, checkable=True, checked=True)
        self.hud_toggle.toggled.connect(self.hud_changed)
        self.reveal_toggle = QAction("Show opponents' policies", self, checkable=True, checked=True)
        self.reveal_toggle.toggled.connect(self.reveal_changed)
        for action in (self.four, self.hud_toggle, self.reveal_toggle):
            menu.addAction(action)
        self.more.setMenu(menu)
        for w in (self.format, self.players, self.depth, self.speed, self.rivals, self.review_button,
                  self.screen_button, self.more):
            bar.addWidget(w)
        return bar

    def action_bar(self):
        col = QVBoxLayout()
        col.setSpacing(8)
        sizes = QHBoxLayout()
        sizes.setSpacing(6)
        self.size_row = sizes
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.amount = QSpinBox()
        self.amount.setMaximum(10 ** 9)
        self.amount.setFixedWidth(104)
        self.amount.setSuffix(" chips")
        self.slider.valueChanged.connect(self.amount.setValue)
        self.amount.valueChanged.connect(self.slider.setValue)
        self.amount.valueChanged.connect(self.update_raise_text)
        self.preset_box = QHBoxLayout()
        self.preset_box.setSpacing(6)
        sizes.addLayout(self.preset_box)
        sizes.addWidget(self.slider, 1)
        sizes.addWidget(self.amount)
        col.addLayout(sizes)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.fold = QPushButton("Fold   F")
        self.fold.setObjectName("fold")
        self.call = QPushButton("Check   C")
        self.call.setObjectName("call")
        self.raise_ = QPushButton("Raise   R")
        self.raise_.setObjectName("raise")
        self.follow = QPushButton("Play coach move   ↵")
        self.follow.setObjectName("primary")
        self.deal = QPushButton("Next hand   Space")
        self.fold.clicked.connect(lambda: self.play("fold"))
        self.call.clicked.connect(lambda: self.play("call"))
        self.raise_.clicked.connect(lambda: self.play("raise", self.amount.value()))
        self.follow.clicked.connect(self.play_coach)
        self.deal.clicked.connect(self.next_hand)
        for b in (self.fold, self.call, self.raise_, self.follow, self.deal):
            b.setMinimumHeight(40)
            row.addWidget(b, 1)
        col.addLayout(row)
        return col

    def side_panel(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(404)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QWidget()
        panel.setObjectName("root")
        box = QVBoxLayout(panel)
        box.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinAndMaxSize)
        box.setContentsMargins(0, 0, 8, 0)
        box.setSpacing(10)
        # Coach, with the policy that coaches you
        head = QHBoxLayout()
        head.setSpacing(8)
        self.coach_tag = label("COACH", "tag", wrap=False)
        head.addWidget(self.coach_tag)
        self.edit_button = QPushButton("Edit ✎")
        self.edit_button.setObjectName("chip")
        self.edit_button.setToolTip("Open the strategy editor: tune parameters, preview ranges, test and auto-tune")
        self.edit_button.clicked.connect(self.open_editor)
        self.strategy = QComboBox()
        self.strategy.setMaxVisibleItems(24)
        self.strategy.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.strategy.setToolTip("The policy that coaches you")
        fill_strategies(self.strategy, first="T10")
        self.strategy.currentIndexChanged.connect(self.strategy_changed)
        head.addWidget(self.strategy, 1)
        head.addWidget(self.edit_button)
        self.action = label("—", "action")
        self.mix = MixBar()
        self.gauge = EquityGauge()
        self.why = label("", "muted")
        self.timing = label("", "faint")
        self.why.setFixedHeight(96)
        self.why.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.values = ValueChart()
        self.values.setVisible(False)
        box.addWidget(card(head, self.action, self.mix, self.gauge, self.values, self.why, self.timing))
        # Compare
        head = QHBoxLayout()
        head.addWidget(label("SAME SPOT, OTHER POLICIES", "tag", wrap=False))
        head.addStretch()
        pin = QPushButton("Pin current")
        pin.setObjectName("chip")
        pin.setToolTip("Add the selected policy to this comparison")
        pin.clicked.connect(self.pin_current)
        head.addWidget(pin)
        self.compare_box = QVBoxLayout()
        self.compare_box.setSpacing(4)
        box.addWidget(card(head, self.compare_box))
        # Range: yours, or the focused opponent's estimate
        self.range_tag = label("PREFLOP RANGE", "tag", wrap=False)
        self.range_note = label("", "faint")
        self.range_note.setFixedHeight(30)
        self.range_note.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.grid = RangeGrid()
        box.addWidget(card(self.range_tag, self.grid, self.range_note))
        # Session
        stats = QGridLayout()
        stats.setHorizontalSpacing(18)
        self.stat = {}
        for k, (key, title) in enumerate((("hands", "Hands"), ("net", "Net"), ("rate", "bb / 100"), ("agree", "With coach"))):
            self.stat[key] = label("0", "stat", wrap=False)
            stats.addWidget(self.stat[key], 0, k)
            self.stat[key + "_title"] = label(title, "faint", wrap=False)
            stats.addWidget(self.stat[key + "_title"], 1, k)
        self.spark = Sparkline()
        head2 = QHBoxLayout()
        self.session_tag = label("SESSION", "tag", wrap=False)
        head2.addWidget(self.session_tag)
        head2.addStretch()
        reset = QPushButton("New table")
        reset.setObjectName("chip")
        reset.clicked.connect(self.new_table)
        head2.addWidget(reset)
        box.addWidget(card(head2, stats, self.spark))
        box.addStretch()
        for k in range(box.count()):
            if box.itemAt(k).widget():
                box.itemAt(k).widget().setFixedWidth(384)
        scroll.setWidget(panel)
        return scroll

    def shortcuts(self):
        for key, slot in (("F", lambda: self.fold.click()), ("C", lambda: self.call.click()),
                          ("R", lambda: self.raise_.click()), ("Space", lambda: self.deal.click()),
                          ("Return", lambda: self.follow.click()), ("Enter", lambda: self.follow.click()),
                          ("A", self.all_in), ("Q", lambda: self.set_mode("quiz" if self.mode != "quiz" else "coach")),
                          ("W", lambda: self.set_mode("watch" if self.mode != "watch" else "coach")),
                          ("Escape", lambda: self.seat_clicked(self.focus) if self.focus is not None else None)):
            QShortcut(QKeySequence(key), self, activated=slot)
        for k in range(1, 6):
            QShortcut(QKeySequence(str(k)), self, activated=lambda k=k: self.preset(k - 1))

    # ----- state changes --------------------------------------------------
    def open_screen(self):
        import subprocess
        command = [sys.executable, '--screen'] if getattr(sys, 'frozen', False) else [sys.executable, '-m', 'desktop', '--screen']
        try:
            subprocess.Popen(command, cwd=None if getattr(sys, 'frozen', False) else str(Path(__file__).resolve().parents[1]))
        except OSError as exc:
            self.status.setText(f'Could not open screen recording: {exc}')

    def sid(self):
        return self.strategy.currentData()

    def set_mode(self, mode):
        self.mode = mode
        for k, (key, _) in enumerate(self.MODES):
            self.segments.button(k).setChecked(key == mode)
        self.timer.start() if mode == "watch" else self.timer.stop()
        self.verdict.setVisible(False)
        self.refresh()

    def choose_opponents(self):
        dialog = OpponentsDialog(self, self.opponents, self.felt.reveal, self.carry, self.table.players)
        if dialog.exec():
            self.set_opponents(dialog.spec(), dialog.reveal.isChecked(), dialog.carry.isChecked())

    def set_opponents(self, spec, reveal=None, carry=None):
        """Seat new opponents (policy ids or RANDOM, five entries) and start a fresh table."""
        self.opponents = list(spec)
        if reveal is not None:
            self.reveal_toggle.setChecked(reveal)
        if carry is not None:
            self.carry = carry
        self.new_table()

    def store_or_none(self):
        """The session store, opened on first use; recording is skipped if the file cannot be opened."""
        if self.store is None:
            try:
                from .sessions import Store
                self.store = Store()
            except Exception as exc:          # a read-only home folder must not stop play
                self.status.setText(f"Sessions are not being saved: {exc}")
                self.store = False
        return self.store or None

    def new_table(self, *_):
        if not hasattr(self, "status"):
            return
        fmt = self.format.currentData()
        sng = fmt == "sng"
        self.depth.setVisible(not sng)
        self.speed.setVisible(sng)
        n = self.players.currentData()
        self.finish_session()
        self.table = LabTable(self.seed, n, self.depth.currentData(), self.opponents[:n - 1], self.carry,
                              fmt, self.speed.currentData())
        self.coach.agreed = self.coach.sized = self.coach.graded = 0
        self.last_matrix = None
        self.matrix_job = None
        self.focus = None
        self.felt.focus = None
        self.saved_hand = None
        self.verdict.setVisible(False)
        store = self.store_or_none()
        if store:
            self.session = store.start_session(fmt, n, self.table.depth_bb, self.table.speed if sng else None,
                                               self.sid(), self.table.lineup, self.seed)
        self.refresh()

    def finish_session(self):
        store = self.store or None
        if store and self.session is not None and self.table is not None:
            t = self.table.tournament()
            store.finish(self.session, t["hero_place"] if t else None, t["hero_prize"] if t else None)
        self.session = None

    def strategy_changed(self, *_):
        self.last_matrix = None
        self.matrix_job = None
        self.refresh()

    def deck_changed(self, on):
        self.felt.colors = FOUR_COLOR if on else TWO_COLOR
        self.felt.update()

    def hud_changed(self, on):
        self.felt.show_hud = on
        self.felt.update()

    def reveal_changed(self, on):
        self.felt.reveal = on
        self.felt.update()

    def seat_clicked(self, player):
        if player == 0 or player == self.focus or self.view["order"][player] is None:
            self.focus = None
        else:
            self.focus = player
        self.felt.focus = self.focus
        self.felt.update()
        self.render_range(self.view["observation"])

    def pin_current(self):
        sid = self.sid()
        if sid not in self.pinned:
            self.pinned = (self.pinned + [sid])[-5:]
            self.refresh()

    def unpin(self, sid):
        self.pinned = [s for s in self.pinned if s != sid]
        self.refresh()

    def next_hand(self):
        if self.table.state.status:
            return
        if self.table.over:
            self.new_table()
            return
        self.table.new_hand()
        self.refresh()

    def all_in(self):
        o = self.view["observation"]
        if o and o["max_raise_to"] is not None:
            self.amount.setValue(o["max_raise_to"])

    def preset(self, index):
        if index < len(self.presets) and self.view["pending"]:
            self.amount.setValue(self.presets[index][1])

    def play(self, action, amount=0):
        view = self.view
        if not view["pending"]:
            return
        if action == "check":
            action = "call"
        o = view["observation"]
        if action == "fold" and not o["to_call"]:
            return
        if action == "raise" and o["min_raise_to"] is None:
            return
        advice = self.advice
        try:
            self.table.act(action, amount)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        verdict = None
        if advice and self.mode != "watch":
            verdict = self.coach.record(action, amount, advice)
            did = ("Raise to " + self.table.in_bb(amount)) if action == "raise" else \
                  (("Call " + self.table.in_bb(o["to_call"])) if o["to_call"] else "Check") if action == "call" else "Fold"
            share = policy_share(action, amount, advice)
            same = f"Same as {advice['strategy']}" if grade(action, amount, {**advice, "policy_details": {}}) == "match" \
                else f"{advice['strategy']} does this {share:.0%} of the time"
            mark = {"match": f"<span style='color:{MINT}'>✓ {same}</span>",
                    "size": f"<span style='color:{GOLD}'>≈ Same action, different size</span>",
                    "differs": f"<span style='color:{RED}'>≠ Different from {advice['strategy']}</span>"}[verdict]
            lost = decision_loss(o, action, amount, bool(exploits(advice["strategy"]))) if verdict != "match" else None
            if lost is not None and lost >= .05:
                mark += f" <span style='color:{MUTED}'>(gives up {lost:.1f} bb)</span>"
            self.verdict.setText(f"{mark} &nbsp;·&nbsp; You: <b>{did}</b> &nbsp;·&nbsp; {advice['strategy']}: <b>{advice['title']}</b>"
                                 f" &nbsp;·&nbsp; <span style='color:{MUTED}'>{advice['reasons'][0]}</span>")
            self.verdict.setVisible(True)
        store = self.store or None
        if advice and store and self.session is not None:
            kind = action if action != "call" or o["to_call"] else "check"
            store.add_decision(self.session, view["hand_no"], view, o, kind, amount, advice,
                               verdict or "watch", self.mode)
        self.refresh()

    def play_coach(self):
        if self.advice and self.view["pending"]:
            self.play(self.advice["action"], self.advice["raise_to"] or 0)

    def watch_step(self):
        if self.mode != "watch":
            return
        if self.view["pending"]:
            self.play(self.advice["action"], self.advice["raise_to"] or 0)
        elif self.view["done"] and not self.table.over:
            self.table.new_hand()
            self.refresh()

    # ----- range grid, computed row by row for policies that use ranges ----
    def start_matrix(self, o):
        sid = self.sid()
        cached = self.coach.cached_matrix(o, sid)
        if cached is not None:
            self.last_matrix = (cached, self.advice["facts"]["hand"])
            return
        if not is_slow(sid):
            self.last_matrix = (self.coach.matrix(o, sid), self.advice["facts"]["hand"])
            return
        self.matrix_job = {"data": o, "sid": sid, "rows": [], "gen": self.coach.matrix_rows(o, sid),
                           "hand": self.advice["facts"]["hand"]}
        self.last_matrix = None
        self.matrix_timer.start()

    def matrix_step(self):
        job = self.matrix_job
        if job is None:
            self.matrix_timer.stop()
            return
        try:
            job["rows"].append(next(job["gen"]))
        except StopIteration:
            self.matrix_timer.stop()
            self.last_matrix = (self.coach.finish_matrix(job["data"], job["sid"], job["rows"]), job["hand"])
            self.matrix_job = None
            self.render_range(self.view["observation"])
            return
        self.render_range(self.view["observation"])

    def finish_matrix_now(self):
        """Complete any row-by-row grid at once (screenshots and tests)."""
        while self.matrix_job is not None:
            self.matrix_step()

    # ----- rendering ------------------------------------------------------
    def refresh(self):
        self.view = view = self.table.view()
        self.felt.set_view(view)
        o = view["observation"]
        pending = view["pending"]
        self.advice = None
        if pending:
            started = time.perf_counter()
            self.advice = self.coach.advise(o, self.sid())
            if not o["board"]:
                self.matrix_job = None
                self.start_matrix(o)
            rows = self.coach.compare(o, self.pinned)
            self.elapsed = (time.perf_counter() - started) * 1000
        else:
            rows = [{"id": s, "kind": None, "title": "—"} for s in self.pinned]
        if self.focus is not None and view["order"][self.focus] is None:
            self.focus = self.felt.focus = None
        self.render_coach(view)
        self.render_compare(rows)
        self.render_range(o)
        self.render_actions(view)
        self.render_log(view)
        self.render_session()
        self.save_hand(view)
        t = view["tournament"]
        if t and t["over"]:
            self.status.setText(f"Tournament over · {ordinal(t['hero_place'])} of {t['entrants']} · "
                                f"{(t['hero_prize'] or 0):.0%} of the prize pool · Space starts a new one")
        elif view["done"]:
            net = view["net_bb"]
            self.status.setText(f"Hand {view['hand_no']} finished · {net:+.1f} bb · Space deals the next hand")
        else:
            self.status.setText("F fold · C check/call · R raise · 1–5 sizes · A all-in · ↵ coach move · Space next hand · "
                                "Q quiz · W watch · click a player for their range      Practice chips. "
                                "Equity is not an EV estimate.")

    def save_hand(self, view):
        store = self.store or None
        if not view["done"] or self.saved_hand == view["hand_no"] or not store or self.session is None:
            return
        self.saved_hand = view["hand_no"]
        t = view["tournament"]
        level = f"{t['blinds'][0]}/{t['blinds'][1]}" if t else None
        store.add_hand(self.session, view, self.log.toPlainText().splitlines(), level)
        if t and t["over"]:
            store.finish(self.session, t["hero_place"], t["hero_prize"])

    def render_coach(self, view):
        sid = self.sid()
        self.coach_tag.setText(f"COACH · {sid}")
        hidden = self.mode == "quiz" and view["pending"]
        rows = value_rows(view["observation"], self.advice) if self.advice and not hidden else []
        self.values.set_rows(rows)
        self.values.setVisible(bool(rows))
        self.why.setVisible(not rows)
        if not self.advice:
            t = view["tournament"]
            if t and t["over"]:
                self.action.setText("You won!" if t["hero_place"] == 1 else f"Finished {ordinal(t['hero_place'])}")
                self.why.setText(f"{(t['hero_prize'] or 0):.0%} of the prize pool. Space starts a new tournament.")
            else:
                self.action.setText("Hand complete" if view["done"] else "—")
                self.why.setText(f"Result {view['net_bb']:+.1f} bb." if view["done"] else "")
            self.gauge.set_values(None, None)
            self.mix.set_parts([])
            self.timing.setText("")
            return
        a = self.advice
        if hidden:
            self.action.setText("Your move first")
            self.why.setText("Quiz mode: act, then compare with the policy. Facts about the spot stay visible.")
            self.mix.set_parts([])
        else:
            self.action.setText(a["title"])
            self.why.setText("\n".join("•  " + r for r in a["reasons"]))
            parts = {}
            for d in a.get("policy_details", {}).get("distribution", []):
                kind = "call" if d["action"] in ("call", "check") else d["action"]
                parts[kind] = parts.get(kind, 0) + d["probability"]
            self.mix.set_parts([(k, parts[k]) for k in ("raise", "call", "fold") if parts.get(k)])
        f = a["facts"]
        icm_check = f.get("icm")
        if f.get("range_equity") is not None:
            self.gauge.set_values(f["range_equity"], f["required_equity"], f["equity"],
                                  icm_check["required"] if icm_check else None)
        else:
            self.gauge.set_values(f["equity"], f["required_equity"], None, icm_check["required"] if icm_check else None)
        path = a.get("policy_details", {}).get("policy_path", "heuristic").replace("_", " ")
        timing = f"{path[:34]} · computed in {self.elapsed:.1f} ms"
        self.timing.setText(a["reasons"][0] if rows else timing)
        self.timing.setToolTip(timing if rows else "")

    def render_compare(self, rows):
        while self.compare_box.count():
            item = self.compare_box.takeAt(0)
            if item.layout():
                while item.layout().count():
                    w = item.layout().takeAt(0).widget()
                    if w:
                        w.setParent(None)
                        w.deleteLater()
        hidden = self.mode == "quiz" and self.view["pending"]
        for r in rows:
            line = QHBoxLayout()
            line.setSpacing(8)
            name = label(f"<b>{r['id']}</b> &nbsp;<span style='color:{MUTED}'>{REGISTRY[r['id']].label.split(' / ')[0][:30]}</span>", wrap=False)
            name.setToolTip(strategy_title(r["id"]))
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            pill = label("?" if hidden else r["title"], wrap=False)
            color = KIND.get(r["kind"], "#22323c") if not hidden else "#22323c"
            dark = r["kind"] in ("raise", "call") and not hidden
            pill.setStyleSheet(f"background:{color}; color:{'#10181c' if dark else MUTED}; border-radius:9px; padding:2px 9px; font-weight:600; font-size:12px;")
            x = QPushButton("×")
            x.setObjectName("x")
            x.setFixedWidth(20)
            x.clicked.connect(lambda _, sid=r["id"]: self.unpin(sid))
            line.addWidget(name, 1)
            line.addWidget(pill)
            line.addWidget(x)
            self.compare_box.addLayout(line)

    def render_range(self, o):
        if self.focus is not None:
            self.render_opponent_range(o)
            return
        hint = "<br>Click a player on the table to see their estimated range."
        sid = self.sid()
        live = bool(o and not o["board"])
        if live and self.mode == "quiz":
            self.grid.set_matrix(None, empty="Hidden in quiz mode\nuntil you act.")
            self.range_tag.setText("YOUR PREFLOP RANGE")
            self.range_note.setText(hint[4:])
            return
        if self.matrix_job is not None:
            job = self.matrix_job
            partial = {"cells": job["rows"]}
            self.grid.set_matrix(partial, job["hand"])
            self.range_tag.setText(f"YOUR PREFLOP RANGE · {job['sid']}")
            self.range_note.setText(f"Reading the ranges… {len(job['rows'])}/13 rows" + hint)
            return
        if not self.last_matrix:
            self.grid.set_matrix(None)
            self.range_tag.setText("YOUR PREFLOP RANGE")
            self.range_note.setText(hint[4:])
            return
        m, hand = self.last_matrix
        self.grid.set_matrix(m, hand, stale=not live)
        self.range_tag.setText(f"YOUR PREFLOP RANGE · {sid} · {m['position']}" + ("" if live else " · THIS HAND"))
        self.range_note.setText(f"<span style='color:{KIND['raise']}'>■</span> raise {m['raise']:.0%} &nbsp; "
                                f"<span style='color:{KIND['call']}'>■</span> call {m['call']:.0%} &nbsp; fold {m['fold']:.0%}"
                                f" &nbsp;·&nbsp; facing {m['facing']}" + hint)

    def render_opponent_range(self, o):
        player = self.focus
        name = self.table.names[player]
        self.range_tag.setText(f"{name.upper()} · ESTIMATED RANGE")
        seat = self.view["order"][player]
        if o:
            self.last_observation = (self.view["hand_no"], o)
        hand, data = getattr(self, "last_observation", (None, None))
        if hand != self.view["hand_no"]:
            data = None
        if data is None or seat is None or seat >= data["players"]:
            self.grid.set_matrix(None, empty="Their range shows during\nyour next decision.")
            self.range_note.setText("Click them again or press Esc for your own range.")
            return
        estimate = self.coach.opponent_range(data, seat)
        if estimate is None:
            self.grid.set_matrix(None, empty=f"{name} has folded.")
            self.range_note.setText("Click them again or press Esc for your own range.")
            return
        self.grid.set_heat(estimate["grid"], self.advice["facts"]["hand"] if self.advice else None)
        acted = "no actions yet, so any two cards" if not estimate["actions"] else \
            f"{estimate['actions']} action{'s' if estimate['actions'] > 1 else ''} read"
        self.range_note.setText(f"Keeps {estimate['width']:.0%} of hands · {acted} · your equity against it "
                                f"{estimate['equity']:.0%}<br>Click {name} again or press Esc for your own range.")
        if estimate["top"]:
            self.range_note.setToolTip("Likeliest: " + " ".join(estimate["top"]))

    def render_actions(self, view):
        o = view["observation"]
        pending = view["pending"] and self.mode != "watch"
        while self.preset_box.count():
            w = self.preset_box.takeAt(0).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        self.presets = bet_presets(o) if o else []
        can_raise = bool(o and o["min_raise_to"] is not None)
        if can_raise:
            lo, hi = o["min_raise_to"], o["max_raise_to"]
            for w in (self.slider, self.amount):
                w.blockSignals(True)
                w.setRange(lo, hi)
                w.blockSignals(False)
            start = self.advice["raise_to"] if self.advice and self.advice["raise_to"] and self.mode != "quiz" else self.presets[0][1]
            self.amount.setValue(start)
            self.slider.setValue(start)
            for k, (text, value) in enumerate(self.presets):
                b = QPushButton(text)
                b.setObjectName("chip")
                b.setToolTip(f"Key {k + 1} · raise to {self.table.in_bb(value)}")
                b.clicked.connect(lambda _, v=value: self.amount.setValue(v))
                b.setEnabled(pending)
                self.preset_box.addWidget(b)
        for w in (self.slider, self.amount, self.raise_):
            w.setEnabled(pending and can_raise)
        self.fold.setEnabled(bool(pending and o["to_call"]))
        self.call.setEnabled(pending)
        self.call.setText(f"Call {self.table.in_bb(o['to_call'])}   C" if o and o["to_call"] else "Check   C")
        self.follow.setEnabled(pending and self.mode == "coach")
        over = self.table.over
        self.deal.setText("New tournament   Space" if over else "Next hand   Space")
        self.deal.setEnabled(view["done"] and (self.mode != "watch" or over))
        self.update_raise_text()

    def update_raise_text(self, *_):
        o = self.view["observation"] if hasattr(self, "view") else None
        if o and o["min_raise_to"] is not None:
            verb = "Bet" if not o["to_call"] and o["board"] else "Raise to"
            self.raise_.setText(f"{verb} {self.table.in_bb(self.amount.value())}   R")
        else:
            self.raise_.setText("Raise   R")

    def render_log(self, view):
        lines, street = [f"· {note}" for note in view["notes"]], None
        for h in view["history"]:
            if h["street"] != street:
                street = h["street"]
                board = " ".join(view["board"][:(0, 3, 4, 5)[street]])
                lines.append(f"— {STREETS[street]}{'  ' + board if board else ''} —")
            lines.append(f"   {h['who']:<6} {h['text']}")
        if view["done"]:
            shown = "   ".join(f"{view['names'][s]} shows {' '.join(c)}" for s, c in view["shown"].items())
            lines.append(f"— Result {view['net_bb']:+.1f} bb{'   ·   ' + shown if shown else ''} —")
        self.log.setPlainText("\n".join(lines) or "Waiting for the first action")
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def render_session(self):
        s = self.table.session()
        t = self.table.tournament()
        self.session_tag.setText("TOURNAMENT" if t else "SESSION")
        self.stat["hands"].setText(str(s["hands"]))
        if t:
            share = t["icm"].get(0, t["hero_prize"] or 0.) if not t["over"] else (t["hero_prize"] or 0.)
            self.stat["net"].setText(f"{self.table.stacks[0] / self.table.bb:.0f} bb")
            self.stat["net"].setStyleSheet(f"color:{TEXT}")
            self.stat["net_title"].setText("Stack")
            self.stat["rate"].setText(f"{share:.0%}")
            self.stat["rate_title"].setText("Prize equity")
        else:
            self.stat["net"].setText(f"{s['net_bb']:+.1f}")
            self.stat["net"].setStyleSheet(f"color:{MINT if s['net_bb'] >= 0 else RED}")
            self.stat["net_title"].setText("Net")
            self.stat["rate"].setText(f"{s['bb_per_100']:+.0f}" if s["hands"] else "—")
            self.stat["rate_title"].setText("bb / 100")
        agree = self.coach.agreement()
        self.stat["agree"].setText("—" if agree is None else f"{agree:.0%}")
        self.spark.set_series(s["series"])

    # ----- other windows --------------------------------------------------
    def open_review(self):
        from .review import ReviewWindow
        store = self.store_or_none()
        if not store:
            return
        self.review_window = ReviewWindow(store, current=self.session, coach=self.sid())
        self.review_window.show()
        self.review_window.raise_()

    def open_editor(self):
        from .editor import StrategyEditor
        dialog = StrategyEditor(self, self.sid(), opponents=list(self.table.lineup), players=self.table.players)
        self.timer.stop()
        accepted = dialog.exec()
        if self.mode == "watch":
            self.timer.start()
        if accepted and dialog.saved is not None:
            refresh_custom()
            fill_strategies(self.strategy, first="T10")
            self.strategy.setCurrentIndex(self.strategy.findData(dialog.saved.id))
            self.coach.agent(dialog.saved.id)
            self.refresh()

    def closeEvent(self, event):
        self.timer.stop()
        self.matrix_timer.stop()
        self.finish_session()
        event.accept()


def prepare(app):
    path = Path(__file__).with_name("assets") / "DejaVuSans.ttf"
    families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(path)))
    if sys.platform != "darwin" and families:
        app.setFont(QFont(families[0]))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)


def main(screenshot=None, seed=None):
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("PokerLab Agent Lab")
    app.setOrganizationName("PokerLab")
    prepare(app)
    window = LabWindow(seed)
    window.show()
    if screenshot:
        app.processEvents()
        window.finish_matrix_now()
        app.processEvents()
        window.grab().save(screenshot)
        return
    sys.exit(app.exec())
