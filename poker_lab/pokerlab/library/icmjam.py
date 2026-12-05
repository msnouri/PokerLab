"""T06: payout-aware jam-or-fold for tournament short stacks.

Two spots, both decided by comparing prize equity (ICM, Malmuth-Harville)
rather than chips:
  * facing an all-in heads-up in the pot: call when equity against the
    jammer's estimated range reaches the equity ICM requires;
  * first in with 20 big blinds or less: jam when the prize equity of jamming,
    with each player behind calling at the rate the fitted range model gives
    for that spot, beats the prize equity of folding.
Everything else goes to T05 (S55 with range equity). Callers are assumed to
call alone, and future betting after a call is assumed absent because someone
is all-in.
"""
from . import Policy, register

MAX_BB = 20


def jam_value(o, iterations=800):
    """Prize equity of folding and of jamming, and the call chance of each player behind."""
    from ..ranges import COMBO_CLASS, estimate, equity_vs, model, pre_context, _seed
    from ..tournament import icm
    n, h, bb = o.players, o.seat, o.big_blind
    stacks, bets = list(o.stacks), list(o.bets)
    folded = {r[0] for r in o.history if r[2] == 'fold'}
    order = list(range(2, n)) + [0, 1] if n > 2 else [1, 0]
    callers = [j for j in order[order.index(h) + 1:] if j not in folded]
    big_blind = 1 if n > 2 else 0
    hero_total = o.stack + o.bet
    # Folding (or checking the big blind) keeps every other bet with its owner.
    keep = [s + b for s, b in zip(stacks, bets)]
    if h != big_blind or o.to_call:
        keep[h] = stacks[h]
        keep[big_blind] += bets[h]
    fold_value = icm(keep, o.payouts)[h]
    ranges = estimate(o.history, n, bb, tuple(o.hole), (), callers)
    fitted = model()
    jam_value_total, nobody, rows = 0., 1., []
    for j in callers:
        total_j = stacks[j] + bets[j]
        price = min(hero_total - bets[j], stacks[j])
        record = (j, 0, 'call', 0, price, o.pot + o.stack, o.street_raises + 1, stacks[j], o.active)
        table = fitted.pre_table(pre_context(record, n, bb))
        calls = table[COMBO_CLASS, 1] + table[COMBO_CLASS, 3]
        weights = ranges[j]
        chance = float((weights * calls).sum())
        eq = equity_vs(tuple(o.hole), (), [weights * calls], iterations, _seed(o.hole, j, o.history))
        eff = min(hero_total, total_j)
        dead = o.pot - bets[h] - bets[j]
        win, lose = list(stacks), list(stacks)
        win[h], win[j] = hero_total + eff + dead, total_j - eff
        lose[h], lose[j] = hero_total - eff, total_j + eff + dead
        reach = nobody * chance
        jam_value_total += reach * (eq * icm(win, o.payouts)[h] + (1 - eq) * icm(lose, o.payouts)[h])
        nobody *= 1 - chance
        rows.append({'seat': j, 'call_chance': chance, 'equity_when_called': eq})
    steal = list(stacks)
    steal[h] = stacks[h] + o.pot
    jam_value_total += nobody * icm(steal, o.payouts)[h]
    return {'jam': jam_value_total, 'fold': fold_value, 'nobody_calls': nobody, 'callers': rows}


@register('T06', 'ICM jam-or-fold · tournament short stacks',
          'Malmuth-Harville ICM (Malmuth 1987); call rates from the fitted range model',
          'Tournament preflop spots at 20 bb or less and all-in calls heads-up; otherwise T05')
class IcmJamFold(Policy):
    def __init__(self):
        super().__init__()
        from dataclasses import replace
        from ..agent import Agent
        self.fallback = Agent(replace(self.fallback.strategy, id='T05', ranges=True))
        self.fallback_id = 'T05'

    def decide(self, o, draw):
        from ..tournament import call_check
        from ..ranges import hero_equity
        if not o.payouts or o.board or not o.stacks:
            return self.defer(o, draw, 'not_a_tournament_preflop_spot')
        check = call_check(o)
        if check is not None:
            eq = hero_equity(o, iterations=1500)
            self.details = {'policy_path': 'icm_call', 'icm': check, 'equity': eq,
                            'scope': f"ICM call needs {check['required']:.0%} equity (chips alone: {check['chip_required']:.0%}); you have {eq:.0%}"}
            return ('call', 0) if eq >= check['required'] else ('fold', 0)
        first_in = o.street_raises == 0 and o.max_raise_to is not None
        if first_in and (o.stack + o.bet) / o.big_blind <= MAX_BB:
            value = jam_value(o)
            self.details = {'policy_path': 'icm_jam', 'icm': value,
                            'scope': f"ICM: jam is worth {value['jam']:.1%} of the prize pool, folding {value['fold']:.1%}"}
            if value['jam'] > value['fold']:
                return 'raise', o.max_raise_to
            return ('call', 0) if not o.to_call else ('fold', 0)
        return self.defer(o, draw, 'deeper_or_facing_a_raise')
