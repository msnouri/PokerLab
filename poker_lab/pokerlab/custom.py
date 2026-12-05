"""Custom strategies saved from the Agent Lab editor.

Each one is a JSON file in the user's PokerLab data folder, named after its id
(U01 to U99), holding the fields of a Strategy. Set POKERLAB_DATA_DIR to use
another folder, as the tests do.
"""
from dataclasses import asdict, fields, replace
import json
import os
import re
import sys
from pathlib import Path

from .strategies import Strategy

ID = re.compile(r'^U\d\d$')
FIELDS = {f.name: f.type for f in fields(Strategy)}


def data_dir():
    override = os.environ.get('POKERLAB_DATA_DIR')
    if override:
        path = Path(override)
    elif sys.platform == 'darwin':
        path = Path.home() / 'Library' / 'Application Support' / 'PokerLab'
    elif os.name == 'nt':
        path = Path(os.environ.get('APPDATA', Path.home())) / 'PokerLab'
    else:
        path = Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local' / 'share')) / 'pokerlab'
    path.mkdir(parents=True, exist_ok=True)
    return path


def strategies_dir(directory=None):
    path = Path(directory) if directory else data_dir() / 'strategies'
    path.mkdir(parents=True, exist_ok=True)
    return path


def from_dict(data):
    """A Strategy from saved JSON; unknown keys and wrong types are rejected."""
    if not isinstance(data, dict) or not ID.match(str(data.get('id', ''))):
        raise ValueError('A custom strategy needs an id from U01 to U99.')
    clean = {}
    for key, value in data.items():
        if key not in FIELDS:
            raise ValueError(f'Unknown strategy field: {key}')
        kind = FIELDS[key]
        if kind in ('bool', bool):
            if not isinstance(value, bool):
                raise ValueError(f'{key} must be true or false.')
        elif kind in ('float', float):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not -1 <= value <= 100:
                raise ValueError(f'{key} must be a number.')
            value = float(value)
        elif not isinstance(value, str):
            raise ValueError(f'{key} must be text.')
        clean[key] = value
    if clean.get('research') or clean.get('policy'):
        raise ValueError('Custom strategies are parameter sets, not research or library policies.')
    return Strategy(**{'family': 'custom', 'label': clean['id'], 'source': 'Saved from the strategy editor',
                       **clean})


def load_custom(directory=None):
    out = []
    for path in sorted(strategies_dir(directory).glob('U*.json')):
        try:
            out.append(from_dict(json.loads(path.read_text())))
        except (ValueError, json.JSONDecodeError, TypeError):
            continue
    return out


def next_id(directory=None):
    used = {s.id for s in load_custom(directory)}
    for k in range(1, 100):
        ident = f'U{k:02d}'
        if ident not in used:
            return ident
    raise ValueError('All 99 custom strategy slots are in use.')


def save_custom(strategy, label, directory=None, ident=None):
    """Save under `ident` (or the next free id) and return the saved Strategy."""
    ident = ident or next_id(directory)
    saved = replace(strategy, id=ident, label=label.strip() or ident, family='custom',
                    source=f'Saved from the strategy editor (started from {strategy.id})'
                    if not ID.match(strategy.id) else strategy.source, research='', policy='')
    path = strategies_dir(directory) / f'{ident}.json'
    path.write_text(json.dumps(asdict(saved), indent=2) + '\n')
    return saved


def delete_custom(ident, directory=None):
    if not ID.match(ident):
        raise ValueError('Only custom strategies can be deleted.')
    path = strategies_dir(directory) / f'{ident}.json'
    if path.exists():
        path.unlink()
