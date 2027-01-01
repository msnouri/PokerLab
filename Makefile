.PHONY: install test report gui lab screen test-gui test-research research-report library-benchmark sng-benchmark ranges tune network network-checks demo
install:
	python3 -m pip install -r requirements.txt
test:
	cd poker_lab && python3 -m unittest discover -s tests -v
gui:
	python3 -m desktop
lab:
	python3 -m desktop --lab
screen:
	python3 -m desktop --screen
library-benchmark:
	cd poker_lab && python3 -m pokerlab.library.benchmark --deals 4000 --workers 4
sng-benchmark:
	cd poker_lab && python3 -m pokerlab.library.sng_benchmark --tournaments 2000 --workers 4
ranges:
	cd poker_lab && python3 -m pokerlab.range_fit fit --hands 150000 --workers 4
	cd poker_lab && python3 -m pokerlab.range_fit validate --hands 20000 --workers 4
tune:
	cd poker_lab && python3 -m pokerlab.tuning --base S55 --ranges --field mixed --workers 4
network:
	cd poker_lab && for seed in 11 12 13 14; do python3 -m pokerlab.valuenet.selfplay --seed $$seed --know 0 --out run$$seed.npz || exit 1; done
	cd poker_lab && python3 -m pokerlab.valuenet.selfplay --join run11.npz run12.npz run13.npz run14.npz
	cd poker_lab && python3 -m pokerlab.valuenet.train
	cd poker_lab && python3 -m pokerlab.valuenet.train --exploit
	cd poker_lab && python3 -m pokerlab.valuenet.selfplay --prizes
	cd poker_lab && python3 -m pokerlab.valuenet.tour
	cd poker_lab && python3 -m pokerlab.valuenet.tour --exploit
network-checks:
	cd poker_lab && python3 -m pokerlab.valuenet.evaluate
	cd poker_lab && python3 -m pokerlab.pluribus S55 T10 T11 T12 --workers 4 --output library_results/pluribus.json
demo:
	QT_QPA_PLATFORM=offscreen python3 scripts/record_agent_lab_demo.py
test-gui:
	QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s desktop/tests -v
test-research:
	PYTHONPATH=poker_lab python3 -m unittest discover -s poker_lab/tests_research -v
research-report:
	python3 research/build_report.py
	cd research && pdflatex -interaction=nonstopmode -halt-on-error poker_research_report.tex
	cd research && pdflatex -interaction=nonstopmode -halt-on-error poker_research_report.tex
report:
	python3 report/build_tables.py
	cd report && pdflatex -interaction=nonstopmode -halt-on-error poker_agent_report.tex
	cd report && pdflatex -interaction=nonstopmode -halt-on-error poker_agent_report.tex
