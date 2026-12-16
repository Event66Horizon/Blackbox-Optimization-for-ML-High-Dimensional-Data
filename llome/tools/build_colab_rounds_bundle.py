"""Add twenty single-round cells; preserve all v3 fingerprinted source files."""
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.build_colab_four_bundle import notebook as original, METHODS


def notebook():
    nb = original()
    cells = []
    def add(kind, text):
        c = dict(cell_type=kind, metadata={}, source=text.splitlines(True))
        if kind == 'code':
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    for cell in nb['cells']:
        text = ''.join(cell['source'])
        if text.startswith('## Module '):
            continue
        if text.startswith('run_experiment('):
            method = text.split("'")[1]
            label = dict(METHODS)[method]
            add('markdown', f'## {label} (five independent round cells)')
            for outer in range(1, 6):
                add('markdown', f'### {label} - outer round {outer}/5')
                add('code', f"run_outer_round('{method}', {outer}, GROUP, COMMON, download=files.download)\n")
            continue
        if text.startswith('# Colab: Four methods'):
            text = '''# Colab: Four methods, 100 x 5 x 5
'''
        text = text.replace('llome_bbo_colab_four_v3.zip', 'llome_bbo_colab_rounds_v3.zip')
        text = text.replace("'llome/tools/colab_four_methods.py' in z.namelist()", "'llome/tools/colab_outer_round.py' in z.namelist()")
        if 'from tools.colab_four_methods import' in text:
            text = 'from tools.colab_outer_round import run_outer_round\n' + text
        text = text.replace('corresponding method module', 'next unfinished round for this method')
        text = text.replace('run_experiment is not defined', 'run_outer_round is not defined')
        add(cell['cell_type'], text)
    for i, c in enumerate(cells):
        c['id'] = f'outer-v3-{i}'
    nb['cells'] = cells
    nb['metadata']['colab']['name'] = 'colab_bbo_outer_rounds_v3.ipynb'
    return nb


def main():
    path = ROOT / 'colab_bbo_outer_rounds_v3.ipynb'
    path.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    old = ROOT.parent / 'bundles' / 'rebuilt' / 'llome_bbo_colab_four_v3.zip'
    if not old.is_file():
        old = ROOT.parent / 'bundles' / old.name
    new = ROOT.parent / 'bundles' / 'rebuilt' / 'llome_bbo_colab_rounds_v3.zip'
    new.parent.mkdir(parents=True, exist_ok=True)
    additions = [path, Path(__file__), ROOT / 'tools/colab_outer_round.py',
                 ROOT / 'tests/test_bbo_outer_round.py']
    names = {'llome/' + p.relative_to(ROOT).as_posix() for p in additions}
    with zipfile.ZipFile(old) as source, zipfile.ZipFile(new, 'w', zipfile.ZIP_DEFLATED) as dest:
        for entry in source.infolist():
            if entry.filename not in names:
                dest.writestr(entry, source.read(entry.filename))
        for p in additions:
            dest.write(p, 'llome/' + p.relative_to(ROOT).as_posix())
    print(new)


if __name__ == '__main__':
    main()
