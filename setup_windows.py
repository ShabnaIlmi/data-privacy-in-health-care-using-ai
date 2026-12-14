"""One-time setup for running CBFL on your own Windows (or Mac/Linux) computer.

Put this file in the cbfl_demo folder (next to prep_demo.py) and run:
    python setup_windows.py

It will:
  1. check the folder path has no spaces (the code breaks on spaces)
  2. replace the old /home/claude/... paths in every .py file with this folder
  3. on Windows, change "python3" to "python" where the server starts each client
  4. check the 4 eICU files are in the eicu subfolder
  5. write run_all.bat (Windows) that runs everything in order
"""
import glob
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'
OLD_BASE = '/home/claude/cbfl_demo/'
OLD_RAW = '/home/claude/eicu/'
NEW_RAW = BASE + 'eicu/'

print('Folder:', BASE)
if ' ' in BASE:
    sys.exit('STOP: the folder path has spaces. Move the folder to a path without spaces, '
             'for example D:/cbfl_demo, and run this again.')

files = glob.glob(BASE + '*.py') + glob.glob(BASE + 'code/*.py')
changed = 0
for f in files:
    if f.endswith('setup_windows.py'):
        continue
    s = open(f, encoding='utf-8').read()
    new = s.replace(OLD_BASE, BASE).replace(OLD_RAW, NEW_RAW)
    if os.name == 'nt':
        new = new.replace("f'python3 ", "f'python ")
    if new != s:
        open(f, 'w', encoding='utf-8').write(new)
        changed += 1
print(f'Paths updated in {changed} files')

needed = ['patient.csv.gz', 'medication.csv.gz', 'diagnosis.csv.gz', 'physicalExam.csv.gz']
missing = [n for n in needed if not os.path.exists(NEW_RAW + n)]
if missing:
    print('WARNING: put these files in', NEW_RAW, '->', ', '.join(missing))
else:
    print('All 4 eICU files found')

py = 'python' if os.name == 'nt' else 'python3'
steps = [
    f'{py} prep_demo.py "{NEW_RAW}" "{BASE}"',
    f'{py} make_splits.py',
    'cd code',
    f'{py} cbfl_server_autoencoder.py',
    f'{py} centralsite.py',
    f'{py} singlesite.py -id=1',
    f'{py} singlesite.py -id=2',
    f'{py} singlesite.py -id=3',
    f'{py} server.py -mt avg',
    f'{py} server.py -mt cbfl',
    'cd ..',
    f'{py} evaluate.py',
]
with open(BASE + 'run_all.bat', 'w') as fh:
    fh.write('@echo off\ncd /d "%~dp0"\n')
    for st in steps:
        if st.startswith('cd'):
            fh.write(st + '\n')
        else:
            fh.write(f'echo === {st} ===\n{st}\nif errorlevel 1 (echo FAILED at: {st} & pause & exit /b 1)\n')
    fh.write('echo ALL DONE - see evaluation_table.csv\npause\n')
print('Wrote run_all.bat')
print('Setup finished. Next: double-click run_all.bat (or run it from the command prompt).')
