<p align="center">
  <img src="docs/media/hero.svg" alt="PokerLab — Play the table. See every policy's reasoning. Coach, compare, replay." width="1100">
</p>

<p align="center">
  <a href="https://github.com/msnouri/PokerLab/actions/workflows/macos-vision.yml"><img src="https://github.com/msnouri/PokerLab/actions/workflows/macos-vision.yml/badge.svg?branch=main" alt="Native Mac checks"></a>
  <a href="https://github.com/msnouri/PokerLab/actions/workflows/linux-vision.yml"><img src="https://github.com/msnouri/PokerLab/actions/workflows/linux-vision.yml/badge.svg?branch=main" alt="Linux capture and OCR checks"></a>
  <a href="https://github.com/msnouri/PokerLab/actions/workflows/repository-verification.yml"><img src="https://github.com/msnouri/PokerLab/actions/workflows/repository-verification.yml/badge.svg?branch=main" alt="Repository evidence checks"></a>
</p>

# PokerLab

**v1.1** · [Weighted river equity and corrected benchmarks](poker_lab/library_results/v1.1/README.md) · [Roadmap](docs/ROADMAP.md)

**A research AI agent for testing and comparing poker strategies.** Explore
heuristic, CFR-family and textbook-theory policies and networks that learned the
game by playing, run reproducible benchmarks, and play against them in a desktop
lab that shows each policy's reasoning and what every action is worth,
estimates every opponent's range from their betting, runs sit and go
tournaments with payout-aware advice, and reviews your decisions afterwards.
Table vision, replay tools, and on-device OCR (Apple Vision on Mac, Tesseract
on Linux) connect observed table state to agent research.

[**Get started on Mac →**](#run-the-desktop-gui-on-mac) ·
[**Get started on Linux →**](#run-the-desktop-gui-on-linux) ·
[Agent Lab guide](docs/AGENT_LAB.md) ·
[Vision Studio guide](desktop/VISION_STUDIO.md) ·
[Mac screen recording](docs/MAC_SCREEN_RECORDING.md) ·
[Research results](research/README.md) ·
[What is verified](docs/VERIFICATION.md)

## See it in action

![Agent Lab walkthrough: coach, policy comparison, opponent ranges, showdown, opponents, quiz, watch, sit and go, review, strategy editor and the Nash jam range](docs/media/agent-lab.gif)

**Sit down, get coached, decide.** `python -m desktop --lab` (or **Open agent
lab** in Studio) deals a hand and puts these next to the table:

- **Coach.** Your policy's move, and what folding, calling and each raise size
  are worth in big blinds, or in prize money in a sit and go. Next to it is your
  equity against the price and, once someone has bet, against the hands they
  are likely to hold.
- **Same spot, other policies.** Pin up to five and see where they disagree.
- **Preflop range.** The policy is asked about all 169 hands in your exact
  spot, so the matrix is what it does, not a drawing of what it should do.
- **Their ranges.** Click any player to see the hands their betting points to.
- **Reads.** VPIP, PFR and aggression under each player, counted from the
  hands you have seen. Hover for 3-bets, c-bets and showdown numbers.
- **Session.** Net big blinds, bb/100 and how often you matched the coach.

| Click a player to read their range | Sit and go, with prize-money prices |
|---|---|
| ![An opponent's estimated range as a heat map, with equity against it](docs/media/agent-lab-range.png) | ![A sit and go on the bubble: ICM price next to the chip price](docs/media/agent-lab-sng.png) |
| **Review the session afterwards** | **Edit, test and tune a strategy** |
| ![Review: agreement by position and street, tendencies, replayable disagreements](docs/media/agent-lab-review.png) | ![Strategy editor: sliders, live range preview, quick test and auto-tune](docs/media/agent-lab-editor.png) |

Play a cash game or a sit and go. At a cash table named opponents keep their
seats, the button moves, stacks carry over and a busted player rebuys. In a
sit and go the blinds rise, busted players leave and the top two are paid, and
when you face an all-in the coach prices the call in prize money (ICM) as well
as in chips. **Opponents…** seats a policy of your choice in each chair, or
random ones whose policy stays hidden until you choose to show it. PokerKit
handles legal actions and settlement.

**Quiz** mode hides the answer until you act and grades the decision. **Watch**
lets the policy play your seat. Every decision is saved on your computer, and
**Review** shows where you differ from a policy by position and street,
most value lost first, with each spot replayable. **Edit ✎** copies a
strategy into an editor where the range grid follows the sliders, a quick test
plays it against your table, and auto-tune searches nearby settings and checks
the winner on fresh deals. Keyboard first: `F` `C` `R`, `1`–`5` for sizes, `↵`
for the coach's move, `Space` for the next hand. [Agent Lab guide](docs/AGENT_LAB.md).

## Policies that learned by playing

**T12** learned poker from self-play alone, with no solver output and no human
hands, and mixes its actions the way a balanced player does. A second network
learned what every action is worth. **T10**, the default coach, plays T12's mix
among strangers. As it gets to know a player, it leaves out the actions that are
worth less against someone like that. **T11** learned only to beat this
repository's bots.

![Agent Lab with T10 as the coach: what calling, folding and each raise size are worth, next to the policy comparison and the range grid](docs/media/agent-lab.png)

|  | S55 | T10 | T11 | T12 |
|---|---|---|---|---|
| **How beatable it is:** what a network trained only against it wins from it with two players at 100 bb. Lower is better | 584 | **48** | 1,650 | 48 |
| The same at a table of six | 1,005 | 17 | – | 17 |
| The same in a sit and go of six: the trained network's share of the prizes (a fair share is 16.7 %) | 59.1 % | 18.3 % | – | 18.3 % |
| **How much it plays like strong players:** same choice as Pluribus or a professional with the same cards | 72 % | 81 % | 24 % | 81 % |
| **Sessions of 300 hands** against random bots, six-max at 100 bb | +41 ± 5 | +138 ± 6 | +636 ± 13 | +54 ± 4 |
| The first 50 of those hands | +45 | +85 | +618 | +49 |
| **Sit and gos** against random bots, share of the prize pool (a fair share is 16.7 %) | 17.3 % | 40.3 % | 46.6 % | 24.3 % |

**Next to strong players.** In 2019 the program Pluribus played 10,000 hands
against thirteen professionals, and every card was published. PokerLab asks each
policy what it would do at all 91,356 decisions. None of these hands were used
for training. `python -m pokerlab.pluribus` in `poker_lab` repeats the test for
any policy.

| A bet on the flop | Folds | Calls | Raises |
|---|---|---|---|
| Thirteen professionals | 47 % | 44 % | 9 % |
| Pluribus | 45 % | 45 % | 10 % |
| T10 | 45 % | 45 % | 10 % |
| S55 | 53 % | 36 % | 10 % |

**Two to six players.** The networks learned at all of these table sizes. The
first two rows show what a network trained against one policy wins when that
policy sits in every other seat and knows nobody, so lower is better. It was not
tested with three or four players.

| Players at the table | 6 | 5 | 4 | 3 | 2 |
|---|---|---|---|---|---|
| Lost by T10 to a network trained against it | **17** | **33** | – | – | **48** |
| Lost by S55 | 1,005 | 958 | – | – | 584 |
| T10 in sessions of 300 hands against random bots | +138 | +147 | +147 | +160 | +206 |
| S55 in the same sessions | +41 | +44 | +34 | +26 | +15 |
| T10's share of the prizes in a sit and go | 40 % | 43 % | 46 % | 49 % | – |
| A fair share | 17 % | 20 % | 25 % | 33 % | – |

Cash results are in big blinds per 100 hands. What T10 earns grows with its record
of the table. It then also becomes easier to beat for someone who knows how it
plays. T10 and T12 are by far the least beatable of the four and still far from
unbeatable. What a trained network wins is a lower bound, and with two players a
perfect player would lose nothing. Apart from the hands of Pluribus, everything
was measured against this repository's bots and networks, not people.
[How they were trained and what did not work](poker_lab/pokerlab/valuenet/README.md) ·
[all results](poker_lab/library_results/README.md).

Older library policies are still here. T05 reads opponents' ranges, T07 adds
parameters found by the automatic tuner, and T06 prices tournament all-ins
under ICM. T08 tests SLME style-mixture ranges and T09 plays a frozen population
mixture from an independently trained Predictive Double Oracle. Across 48,000
test hands neither T08 nor T09 established an improvement over S55.
[Methods, scope and results](research/OPPONENT_POPULATION.md). The JSON bot still
defaults to S55, which needs no history or stacks.

With one opponent on the river, PokerLab weights every legal holding by its
estimated probability. Session review refreshes this value for saved hands
without changing the original records.
[See a decision that changed](poker_lab/library_results/v1.1/README.md).

## Vision Studio: read a table from pixels

![Vision Studio: actual reading, calibration, replay and diagnostics](docs/media/vision-tour.gif)

**Observe → calibrate → replay → inspect.** Follow cards, pot amounts, stacks,
controls and per-field uncertainty. Trace a reading back to its source pixels.
Save layouts and replay observations before changing the model.

**Record locally on Mac or Linux.** Open **Mac screen** / **Linux screen** in Studio (or
**Screen recording ↗** in Agent Lab), choose a source, and preview or save a silent MP4.
Mac uses ScreenCaptureKit; Linux uses X11 window capture or the Wayland desktop
sharing picker. Video recording runs independently
of OCR and includes a capture-timing sidecar. Start directly with
`bash "Launch Poker Lab.command" --screen`.
[Setup, recording controls, calibration and limits](docs/MAC_SCREEN_RECORDING.md).
[Linux installation and sharing](docs/LINUX.md).

| See the state | Keep the evidence | Compare the policies |
|---|---|---|
| 53 fields for a six-seat table, with explicit unknowns and stale-state checks | Calibrated regions, labelled examples, saved sessions and timing diagnostics | 80 heuristic configurations, six CFR-family research options, twelve library policies and your own. Two to six players, cash or sit and go |

*The GIFs and screenshots show the actual Qt app with generated practice
tables, recorded on Linux/offscreen. They are edited walkthroughs, not live-client recordings or
latency benchmarks. [Recording scripts and provenance](docs/VERIFICATION.md#readme-demo-provenance).*

## Evidence you can inspect

- **Native Mac CI:** Apple Silicon and Intel, GUI/worker/observation checks,
  research-solver checks and native Apple Vision replay. JSON artifacts are
  uploaded by each job. [Verification ledger](docs/VERIFICATION.md).
- **Linux CI:** GUI, capture/recording lifecycle, native Tesseract replay, and
  capture/resize/move/MP4 checks on a real X11 fixture under Xvfb/Openbox.
  Wayland portal integration still needs a real desktop session.
- **Recorded Mac replay:** 1,270/1,272 fields read on ARM and 1,268/1,272 on
  Intel, with zero wrong accepted values. Changed-frame recognition p95:
  **1.36 s / 3.54 s**. These 24-frame calibrated fixtures exclude capture,
  display and startup; live end-to-end performance still needs device testing.
- **Research you can rerun:** 21 papers and **385,000 hands** across the initial
  and revised paper-policy experiments, with raw outcomes, paired confidence
  intervals and frozen-model hashes. [Research PDF](research/poker_research_report.pdf)
  · [LaTeX](research/poker_research_report.tex) · [Reading list](research/READING_LIST.md).
- **New offline solver experiment:** [IRO-PRM+](research/IRO_PRM_PLUS.md),
  comparing latest and averaged policies against CFR+, PDCFR+ and heuristic
  S55 under equal training-time budgets. [Separate results and raw hands](poker_lab/research_results/iro_prm_2026_11/README.md).
- **Original study and external comparison:** book-inspired policies, validation,
  tournaments and adapted open-source opponents. [Original PDF](report/poker_agent_report.pdf)
  · [LaTeX](report/poker_agent_report.tex).

## Findings

- 80 original heuristic policies: 16 families with five parameter variants.
- Every candidate completed 500 direct self-play hands and 500 common-opponent
  hands; 25 shortlisted candidates received 2,000 fresh validation hands each.
- Eight finalists were evaluated in 3,072 eight-player sit-and-gos. S55
  (equity realization and pot control) had the highest mean across the three
  tested fields, without statistically separating from every finalist.
- External comparison: 70,000 heads-up hands, 35,000 eight-player cash hands,
  and 896 tournaments against seven adapted Neuron Poker example policies.
- S55 led those tournament comparisons but lost heavily to aggressive
  example policies in heads-up cash play. That external comparison did not
  benchmark a pretrained DQN or CFR policy. The separate research study tests
  our own reduced CFR-family blueprints. **No general superiority claim is supported.**

- The [v1.1 cash benchmark](poker_lab/library_results/v1.1/README.md) covers
  448,000 simulated hands across seven policies and four formats. Each
  confidence interval uses 4,000 independent deals, with all seats averaged
  per deal. The same page reports the T05 and T08 replay and tournament pilot.
- The range model was fitted to 970,066 simulated decisions. Its validation
  uses the same policy population. We kept [T07's original parameters](poker_lab/tuning_results/README.md)
  fixed so that replays measure the effect of correcting the equity calculation.
- In 2,000 six-player turbo sit and gos among strangers, T06 (ICM jam-or-fold)
  took 33.2 % of the prize pool, T10 25.3 % and S55 21.1 %. A fair share is
  16.7 %.
- All of these numbers are against this repository's own bots, and the range
  model was fitted to the same population. They show what reading opponents is
  worth when the model fits them, not how the policies fare against people.

The simulations assume ordinary two-card no-limit Texas Hold'em. Tournament
payouts and the full blind schedule are research assumptions, not a verified
event submission. Read the report's methodology and adapter limitations.

## Repository contents

| Location | Contents |
|---|---|
| [`report/`](report/) | Combined LaTeX report, PDF, figures, and data-driven tables |
| [`poker_lab/pokerlab/`](poker_lab/pokerlab/) | Agent, 80-policy registry, PokerKit wrapper, experiments and analysis |
| [`poker_lab/results/`](poker_lab/results/) | Initial screening, validation and tournament raw/summary results |
| [`poker_lab/strategies.csv`](poker_lab/strategies.csv) | All 80 numerical configurations and conceptual attribution |
| [`github_comparison/`](github_comparison/) | External-policy adapter, source downloader, results and source inventory |
| [`poker_lab/tests/`](poker_lab/tests/) | Legality, determinism, information boundaries, equity and settlement checks |
| [`desktop/`](desktop/) | Vision Studio, Agent Lab with session review and strategy editor, first workbench, calibrated vision, tests, and Mac setup guide |
| [`poker_lab/pokerlab/library/`](poker_lab/pokerlab/library/) | Plug-in policies T01 to T12, the push/fold solver, and the cash and sit and go benchmarks |
| [`poker_lab/pokerlab/valuenet/`](poker_lab/pokerlab/valuenet/) | The networks behind T10 to T12, their training and a fast simulator in C |
| [`poker_lab/pokerlab/pluribus.py`](poker_lab/pokerlab/pluribus.py) | The 10,000 published hands of Pluribus and professional players, and the comparison of any policy with them |
| [`poker_lab/pokerlab/ranges.py`](poker_lab/pokerlab/ranges.py) | Opponent range estimates and equity against them, fitted by `range_fit.py` and checked in [`range_results/`](poker_lab/range_results/) |
| [`poker_lab/pokerlab/tournament.py`](poker_lab/pokerlab/tournament.py) | Sit and go structure, ICM and the tournament runner |
| [`poker_lab/pokerlab/tuning.py`](poker_lab/pokerlab/tuning.py) | Automatic tuning on paired deals, with its runs in [`tuning_results/`](poker_lab/tuning_results/) |
| [`docs/`](docs/) | [Agent Lab](docs/AGENT_LAB.md), [adding a strategy](docs/ADDING_A_STRATEGY.md), [roadmap](docs/ROADMAP.md), verification ledger |
| [`packaging/`](packaging/) | PyInstaller recipe for a Mac app bundle (unsigned; untested on macOS) |
| [`research/`](research/) | Paper catalog, BibTeX, research report, figures and reproduction guide |
| [`poker_lab/research_results/`](poker_lab/research_results/) | Frozen-policy benchmark, duplicate-deal raw hands, retained initial screen |

## Run the desktop GUI on Mac

Requires macOS 13+ and Python 3.12, on Intel or Apple Silicon. Download this
repository, extract it, and double-click **Launch Poker Lab.command**. The
launcher installs the GUI dependencies in a local virtual environment on its
first run. If Finder does not launch it, open Terminal in the extracted folder:

```bash
bash "Launch Poker Lab.command"
```

Vision Studio starts with a generated replay that the reader actually analyzes.
On Mac, number/text OCR uses Apple Vision; no Tesseract installation is needed
for Studio. Live capture requires Screen Recording permission. Each external
table design needs its own calibrated regions and labelled visual examples.
This is a source application, not a signed standalone `.app`.

See the [Vision Studio guide](desktop/VISION_STUDIO.md) for setup, the complete
feature table, data fields, benchmarks, and remaining native-device checks.
The **Open agent lab** button in Studio, or `bash "Launch Poker Lab.command" --lab`,
opens the [Agent Lab](docs/AGENT_LAB.md): cash games for two to six players at
five stack depths, or sit and gos, with all 98 policies and any you save from the
editor. Research options R01 to R06 and library policies T01 to T12 show
whether their own model or a fallback produced each action.
`python -m desktop --classic` opens the first workbench.

## Run the desktop GUI on Linux

Use Python 3.12 on Ubuntu 24.04 x86_64 (the Linux CI target). Install the
[system dependencies](docs/LINUX.md#install-and-launch), then run:

```bash
bash launch-linux.sh
bash launch-linux.sh --lab
bash launch-linux.sh --screen
```

The launcher installs isolated GUI dependencies on first use. X11 supports
selected-window capture; Wayland uses your desktop's sharing picker through
PipeWire/XDG Desktop Portal. Linux OCR uses a persistent native Tesseract
instance. All policies, practice modes, calibration, replay and local MP4
recording are shared with the Mac version. See the [Linux guide](docs/LINUX.md)
for permission behavior, libraries, troubleshooting and validation limits.

## Install and test

Python 3.12+ is recommended; the recorded experiments used Python 3.12.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
```

## Reproduce the original experiment

```bash
cd poker_lab
python -m pokerlab.experiment --stage all --hands 500 --validation-hands 2000 --tables 128 --workers 8
python -m pokerlab.analyze
python -m pokerlab.bot < example_observation.jsonl
```

The bot defaults to S55. Choose a different candidate with `--strategy S01`
through `--strategy S80`, a research option `R01` through `R06`, a library
policy `T01` through `T12`, or a strategy saved in the Agent Lab editor
(`U01` and up). T10 to T12 need every seat's stack, bet and action in the
observation and play as T06 without them. To add your own, see
[Adding a strategy](docs/ADDING_A_STRATEGY.md).
The JSON interface is neutral and requires mapping
to a competition's actual SDK.

## Verify the v1.1 evaluation

From the repository root after installing the research requirements, run the
following checks. Both read stored results without simulating new hands.

```bash
PYTHONPATH=poker_lab python -m pokerlab.library.benchmark --audit --output poker_lab/library_results/v1.1
PYTHONPATH=poker_lab python -m pokerlab.research.river_replay --audit --output poker_lab/library_results/v1.1
```

See [v1.1 reproduction instructions](poker_lab/library_results/v1.1/README.md)
for new runs. Historical training commands are in the [range model](poker_lab/range_results/README.md)
and [tuning](poker_lab/tuning_results/README.md) notes.

## Reproduce the range model, tournament, tuning and network results

```bash
cd poker_lab
python -m pokerlab.range_fit fit --hands 150000 --workers 8         # pokerlab/range_model.json
python -m pokerlab.range_fit validate --hands 20000 --workers 8     # range_results/validation.json
python -m pokerlab.library.benchmark --deals 4000 --workers 8       # library_results/benchmark.json
python -m pokerlab.library.sng_benchmark --tournaments 2000 --workers 8
python -m pokerlab.tuning --base S55 --ranges --field mixed --workers 8
python -m pokerlab.valuenet.evaluate                                # library_results/value_network.json
python -m pokerlab.pluribus S55 T10 T11 T12 --workers 8 --output library_results/pluribus.json
```

Every run is seeded, so the same command gives the same numbers. Each results
folder has a README that explains them. `make network` trains T10 to T12 again,
which takes about five hours on two cores and needs a C compiler and 8 GB of
free disk space. Those networks come out somewhat different, because the published
T12 also joins a longer run and because rounding differs between processors.

## Reproduce the external-policy comparison

From the repository root:

```bash
python github_comparison/download_sources.py
PYTHONHASHSEED=0 python github_comparison/benchmark.py --deals 5000 --tables 128 --workers 8
python github_comparison/build_report.py
```

The downloader obtains only the pinned, reviewed example source files and
license. Those files are ignored by Git. Both policies use our shared equity
feature; the native Neuron Poker environment and its full equity pipeline
are not reproduced. Read [`github_comparison/README.md`](github_comparison/README.md).

## Compile the LaTeX report

Use a normal TeX Live installation containing `pdflatex`, `geometry`,
`graphicx`, `booktabs`, `tabularx`, `longtable`, `xcolor`, `hyperref`,
`microtype`, `enumitem`, `fancyhdr`, and Latin Modern fonts (`lmodern`).

```bash
make report
```

`report/build_tables.py` regenerates numerical tables from the tracked CSVs.
It does not rerun any poker matches. The included PDF corresponds to the
included source and recorded results. Raw simulation outcomes are seeded;
timing and floating-point presentation can vary by platform.

## Attribution and scope

The report attributes concepts to the reviewed instructional books and names
the inspected GitHub projects. Parameter values and the heuristic policy
implementations are experimental choices, not author-prescribed systems.
The uploaded books and their extracted text are not part of this repository.

The project uses PokerKit and eval7; Treys is used for independent evaluator
tests. See [`THIRD_PARTY_NOTICES.txt`](poker_lab/THIRD_PARTY_NOTICES.txt).
The source downloader preserves the external project's license. No external
API is used during gameplay, and no poker client is automated. Major poker
sites prohibit bots and real-time assistance; PokerLab is for practice tables,
benchmarks and study. See the scope note in the [roadmap](docs/ROADMAP.md).
