"""Rebuild the December study's Markdown and standalone LaTeX from audited data."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'poker_lab'))
from pokerlab.research.opponent_population_benchmark import OUTPUT, audit


def main():
    directory = ROOT/OUTPUT
    audit(directory)
    data = json.loads((directory/'benchmark.json').read_text())
    solver = json.loads((directory/'solver_test.json').read_text())
    population = json.loads((ROOT/'poker_lab/pokerlab/research/pdo_mixture.json').read_text())
    training = json.loads((ROOT/'poker_lab/pokerlab/research/pdo_training.json').read_text())
    scores = json.loads((directory/'range_test.json').read_text())
    fields = {'s55':'S55 opponent','calibration_population':'Four-style population','novel_style':'Novel parameter style'}
    def ci(row):
        low,high = row['ci95']
        return f"{row['mean_bb_per_100']:+.2f} [{low:+.2f}, {high:+.2f}]"
    text = ['# SLME / Predictive Double Oracle: retained December 7, 2026 experiment','',
        '**Neither experimental policy established an improvement after the twelve planned paired tests were corrected. S55 remains the default.** The learned finite-game admission solver was slower than classical DO. These are our independent local results, not the authors’ reported benchmarks.','',
        '[Algorithms, primary sources, limitations and reproduction](../../../research/OPPONENT_POPULATION.md) · [LaTeX report](../../../research/opponent_population_report.tex) · [PDF](../../../research/opponent_population_report.pdf)','',
        '## Scored Hold’em results','',
        '48,000 hands: four frozen candidates × three fields × 2,000 independent deals × two seats. Heads-up no-limit cash, 100 BB, reset stacks, no rake. Each seat pair is one statistical unit. Same physical deals and seat RNG streams across candidates. Units are BB/100; brackets are marginal Student-t 95% confidence intervals.','',
        '| Opponent field | S55 | T05 existing ranges | T08 SLME | T09 population |','|---|---:|---:|---:|---:|']
    performance = {(r['field'],r['candidate']):r for r in data['statistics']['performance']}
    for f,label in fields.items():
        text.append('| '+label+' | '+' | '.join(ci(performance[f,c]) for c in ('S55','T05','T08','T09'))+' |')
    text += ['','The four-style field uses S08/S18/S23/S33, as in calibration, on entirely new deals. The novel field is a single fixed heuristic parameter configuration absent from the original eighty, not a certified unrepresentable strategy. S55 self-play cancels exactly in this duplicate protocol.','',
        '## Paired differences','',
        'Each contrast subtracts baseline and candidate results on the same independent deal pair. The adjusted p-values apply Holm’s procedure to all twelve planned contrasts. Individual intervals are not simultaneous confidence intervals.','',
        '| Field | Candidate − baseline | Difference, BB/100 [95% CI] | Holm p |','|---|---|---:|---:|']
    for r in data['statistics']['paired_contrasts']:
        text.append(f"| {fields[r['field']]} | {r['candidate']} − {r['baseline']} | {ci(r)} | {r['holm_p']:.4f} |")
    text += ['','## Finite-game solver results','',
        'The 96 held-out games are separate from PPO training and validation. Three additional exact Kuhn subset tests are in the raw solver records. Every exported solution is audited against its retained matrix; the 64×64 Kuhn normal form also independently recovers value −1/18.','',
        '| Method | Mean admissions, 96 fresh games | Mean solver time (ms) | Admissions, 80-policy matrix | Solver time there (ms) |','|---|---:|---:|---:|---:|']
    labels = {'double_oracle':'Classical DO','predictive_do':'Local learned PDO','random_admission':'Random candidate admission'}
    for method,label in labels.items():
        rows = [r for r in solver['records'] if r['family']=='heldout' and r['method']==method]
        pop = population['solvers'][method]
        text.append(f"| {label} | {np.mean([r['admissions'] for r in rows]):.2f} | {1000*np.mean([r['seconds'] for r in rows]):.2f} | {pop['admissions']} | {1000*pop['seconds']:.2f} |")
    text += ['',f"The PPO training cost was {training['seconds']:.2f} seconds on this CPU, separate from solver timings. The empirical population needed 151,680 simulation hands before any solver ran. Matrix-entry accesses therefore do not measure saved simulation queries. A near-zero gap certifies only this noisy finite payoff matrix, not full Hold’em or unknown true payoffs.",'',
        '## Inference and latency','',
        f"SLME’s held-out public-action log score gains {scores['paired_log_score_gain']:.6f} nats/hand over a uniform style prior on 500 new partial histories. This is predictive evidence, not a win-rate claim. A controlled representable mixture recovers 0.75/0.25 weights.",'',
        '| Field | Policy | Decisions | p50 (ms) | p95 (ms) |','|---|---|---:|---:|---:|']
    for key,r in data['decision_latency_ms'].items():
        f,c = key.split(':')
        text.append(f"| {fields[f]} | {c} | {r['decisions']} | {r['p50']:.3f} | {r['p95']:.3f} |")
    text += ['','Policy-call timings were collected under four-worker load on the recorded Linux host. They exclude capture, OCR, UI, cold start and networking; they are not end-to-end response guarantees. T08 is materially slower than T05 in these calls. T09’s first call includes constructing its selected heuristic.','',
        '## Evidence and audit','',
        '- `hands.csv.gz`: all scored raw chip results, field/candidate/deal/seat and seed; deterministic gzip.','- `benchmark.json`: all intervals, paired tests, policy paths, timings, environment and asset/data hashes.','- `source_snapshot.zip`: source files and the pre-existing preflop/range assets needed to reproduce this dated experiment.','- `population.npz` / `population_meta.json`: all 151,680 raw training outcomes and the reconstructed antisymmetric payoff matrix.','- `calibration.json`: only learner cards and public observations; opponent hole cards are absent. `calibration_likelihoods.npz` permits independent EM replay.','- `solver_test.json`: full held-out matrices, solution distributions, gaps, traces and timings for all three solvers.','- `range_test.npz` / `range_test.json`: new partial-history likelihoods and predictive scores.','- Frozen style tables, profile, PPO actor/critic checkpoint, training log and population mixture ship under `poker_lab/pokerlab/research/`.','',
        'The read-only audit reconstructs the population matrix, recomputes every scored confidence interval and adjusted comparison, replays EM, checks all solver gaps, and verifies retained hashes. No online game was accessed. Other historical experiment outputs remain unchanged.','']
    (directory/'README.md').write_text('\n'.join(text))
    # Standalone supplement: the historical research PDF retains its dated scope.
    tex = [r'\documentclass[11pt]{article}',r'\usepackage[margin=1in]{geometry}',r'\usepackage{booktabs,hyperref}',
        r'\title{SLME and Predictive Double Oracle: Independent PokerLab Experiments}',
        r'\author{PokerLab}',r'\date{December 7, 2026}',r'\begin{document}',r'\maketitle',
        r'\noindent Neither candidate established an improvement after twelve planned paired comparisons were corrected using Holm\textquotesingle s method. S55 remains the default. The local learned admission solver was slower than classical Double Oracle.',
        r'\section{Scope and methods}',
        r'T08 implements maximum-likelihood EM over a fitted 80-style likelihood library; hidden hands and the latent style are marginalized. The prior uses 500 partial histories after 48,000 labeled simulator training hands. Its action-feature adapter is approximate and its population prior frozen. OISR is not implemented.',
        r'T09 uses independently trained graph-actor PPO with a privileged full-matrix critic: 64 updates, six episodes per update, 16 hidden units, and separate validation. The Hold\textquotesingle em matrix was excluded from PPO training. All 3,160 heuristic pairs were measured on 24 duplicate deals in both seats (151,680 hands), then solved to produce a frozen mixture sampled once per hand. A matrix equilibrium is not full-game exploitability.',
        r'\section{Held-out play}',
        r'The 48,000 scored hands use heads-up no-limit Hold\textquotesingle em with 100-BB reset stacks and no rake. Four candidates face three fields on 2,000 identical deals each, repeated in both seats. Each pair is one independent unit. The following are paired candidate-minus-baseline differences in BB/100, with marginal Student-$t$ 95\% intervals. Twelve tests share a Holm correction.',
        r'\begin{center}\small\begin{tabular}{llrr}\toprule Field & Comparison & Difference [95\% CI] & Holm $p$ \\ \midrule']
    for r in data['statistics']['paired_contrasts']:
        tex.append(f"{fields[r['field']]} & {r['candidate']} $-$ {r['baseline']} & {ci(r)} & {r['holm_p']:.4f}"+r' \\')
    tex += [r'\bottomrule\end{tabular}\end{center}',r'\section{Finite-game evaluation and limits}',
        r'On 96 new finite games, mean admissions were 4.02 for classical DO, 5.58 for learned local PDO and 7.95 for random admission. On the measured Hold\textquotesingle em population they were 49, 58 and 85 respectively. Every final gap is independently checked against its retained matrix. Exact Kuhn enumeration recovers value $-1/18$.',
        r'The 500-hand held-out predictive log-score gain for SLME is 0.00318 nats per hand over a uniform style prior. This does not establish stronger play or true-style recovery. Observed T08 p95 policy-call latency is roughly 18--22 ms on this Linux CPU, excluding capture, OCR, UI and cold start. No online games or multiplayer experiments were run.',
        r'\section{Sources and evidence}',
        r'Both sources are preprints; author benchmarks are not independently reproduced here. Nguyen, Seo and Wang: \url{https://arxiv.org/abs/2611.40619v1}. Murthy, Guan, Fridovich-Keil and Topcu: \url{https://arxiv.org/abs/2612.05665v1}. Their poker experiments concern fixed-bet Leduc and Kuhn respectively, not full no-limit Hold\textquotesingle em.',
        r'Code, raw outcomes, checkpoints, hashes, solver matrices and reproducible audits: \url{https://github.com/msnouri/PokerLab/tree/main/poker_lab/research_results/opponent_population_2026_12}. Full scope and reproduction notes: \url{https://github.com/msnouri/PokerLab/blob/main/research/OPPONENT_POPULATION.md}.',r'\end{document}','']
    (ROOT/'research/opponent_population_report.tex').write_text('\n'.join(tex))


if __name__ == '__main__':
    main()
