"""Read-only audit of published claims, benchmark data, links and demo media."""
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

from PIL import Image, ImageSequence

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'poker_lab'))


def main():
    from pokerlab.strategies import all_strategies,selectable_strategies
    assert len(all_strategies())==80 and len(selectable_strategies())==98
    papers=json.loads((ROOT/'research/papers.json').read_text())['papers']
    assert len(papers)==21 and any(p['id']=='iro_prm_plus' for p in papers)
    from pokerlab.library.benchmark import audit as audit_cash
    from pokerlab.research.river_replay import audit as audit_river
    release = ROOT / 'poker_lab/library_results/v1.1'
    cash = audit_cash(release)
    cash_hands = sum(a.size for a in cash.values())
    replayed = audit_river(release)
    assert cash_hands == 448000 and replayed == 24000
    learned_hands = sum(a.size for a in audit_cash(ROOT / 'poker_lab/library_results/learned').values())
    assert learned_hands == 256000
    from pokerlab import pluribus
    published=json.loads((ROOT/'poker_lab/library_results/pluribus.json').read_text())
    counted=pluribus.compare([],workers=1)['spots']  # what the players did, counted again from the hands
    for spot,rows in counted.items():
        for who,row in rows.items():assert published['spots'][spot][who]==row,(spot,who)
    pluribus_decisions=sum(row['decisions'] for row in counted['all'].values())
    assert published['hands']==pluribus.count()==10000 and pluribus_decisions==91356
    from pokerlab.research.last_iterate import audit as audit_last_iterate
    last_iterate=audit_last_iterate(ROOT/'poker_lab/research_results/iro_prm_2026_11')
    from pokerlab.research.opponent_population_benchmark import audit as audit_population
    population=audit_population(ROOT/'poker_lab/research_results/opponent_population_2026_12')
    spec=importlib.util.spec_from_file_location('research_report',ROOT/'research/build_report.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    final=json.loads((module.RESULTS/'benchmark.json').read_text());module.audit(final)
    initial=module.RESULTS/'screening_v1'
    data=json.loads((initial/'benchmark.json').read_text())
    assert hashlib.sha256((initial/'hands.csv.gz').read_bytes()).hexdigest()==data['raw_sha256']
    assert hashlib.sha256((initial/'blueprints.json').read_bytes()).hexdigest()==data['blueprint_sha256']
    with gzip.open(initial/'hands.csv.gz','rt') as f:initial_count=sum(1 for _ in csv.DictReader(f))
    assert initial_count==data['total_hands']==192500
    manifest=json.loads((module.RESULTS/'manifest.json').read_text())
    for path,digest in manifest['sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    checked_links=0
    for path in ROOT.rglob('*.md'):
        if any(part.startswith('.') or part in ('upstream','node_modules') for part in path.relative_to(ROOT).parts):continue
        content=path.read_text()
        targets=re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',content)+re.findall(r'(?:src|href)="([^"]+)"',content)
        for target in targets:
            if re.match(r'^(?:[a-z]+:|#|/)',target):continue
            target=target.split('#')[0].split(' "')[0].strip('<>')
            assert (path.parent/target).exists(),f'Broken local link in {path}: {target}'
            checked_links+=1
    media=json.loads((ROOT/'docs/media/manifest.json').read_text())
    for item in media['outputs']:
        path=ROOT/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
        with Image.open(path) as image:
            assert image.is_animated and image.n_frames>1
            if path.name=='vision-tour.gif':
                colors=image.convert('RGB').getcolors(image.width*image.height)
                red_pixels=sum(count for count,(r,g,b) in colors if r>180 and g<40 and b<40)
                assert red_pixels>=10,'GIF palette lost the red suit marks'
            duration=sum(f.info.get('duration',0) for f in ImageSequence.Iterator(image))
            assert duration==item['duration_ms'],(path,duration,item['duration_ms'])
        assert item['bytes']<8_000_000,'README GIF exceeds 8 MB budget'
    for item in media.get('stills',[]):
        path=ROOT/item['path'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],path
        with Image.open(path) as image:
            assert image.format=='PNG' and list(image.size)==item['size'],path
    for arch in ('arm64','intel'):
        d=json.loads((ROOT/f'desktop/validation-v2-macos-{arch}.json').read_text())
        assert d['fields_wrong']==d['repeat_fields_wrong']==0
        assert d['coverage']>=.98 and d['critical_correct_frames']/d['frames']>=.85
        assert d['validation']['passed']
    summary={'passed':True,'original_policies':80,'selectable_policies':98,'papers':len(papers),
        'v1_1_cash_hands':cash_hands,'v1_1_replayed_hands':replayed,'learned_cash_hands':learned_hands,
        'pluribus_decisions':pluribus_decisions,
        'last_iterate_experiment':last_iterate,
        'opponent_population_experiment':population,
        'audited_final_hands':final['total_hands'],'retained_initial_hands':initial_count,
        'local_links_checked':checked_links,'animations_checked':len(media['outputs']),
        'stills_checked':len(media.get('stills',[])),
        'scope':'Data, media and link integrity; not live capture or production accuracy.'}
    if '--output' in sys.argv:
        Path(sys.argv[sys.argv.index('--output')+1]).write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
