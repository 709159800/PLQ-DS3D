import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PROJECTS={'frd3d':'ZB3D_FRD3D','optsnd':'ZB3D_OPTSND','cps3dseg':'ZB3D_CPS3DSeg','rsrd':'ZB3D_RSRD'}

def run(filename):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--dataset',choices=PROJECTS,default='frd3d')
    args,rest=parser.parse_known_args()
    if isinstance(filename,dict):filename=filename[args.dataset]
    project=ROOT/'.local'/'models'/'plq_ds3d'/PROJECTS[args.dataset]
    script=project/'tools'/filename
    if not script.is_file():raise SystemExit('Run scripts/configure_paths.py first.')
    raise SystemExit(subprocess.call([sys.executable,str(script),*rest],cwd=project))
