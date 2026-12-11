"""Configure a local copy of the source templates without changing the templates."""
import argparse
import ast
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frd3d-root',type=Path,required=True)
    parser.add_argument('--qwen-model',type=Path,required=True)
    parser.add_argument('--oneformer-checkpoint',type=Path,required=True)
    parser.add_argument('--public-data-root',type=Path,default=ROOT/'datasets')
    parser.add_argument('--external-root',type=Path,default=ROOT/'external')
    args=parser.parse_args()
    work=ROOT/'.local'/'models'
    replacements={
        '__FRD3D_ROOT__':args.frd3d_root.resolve().as_posix(),
        '__PLQ_ROOT__':(work/'plq_ds3d').as_posix(),
        '__BASELINES_ROOT__':(work/'baselines').as_posix(),
        '__PUBLIC_DATA_ROOT__':args.public_data_root.resolve().as_posix(),
        '__EXTERNAL_ROOT__':args.external_root.resolve().as_posix(),
        '__QWEN_MODEL__':args.qwen_model.resolve().as_posix(),
        '__ONEFORMER_CHECKPOINT__':args.oneformer_checkpoint.resolve().as_posix(),
    }
    count=0
    for source in (ROOT/'models').rglob('*'):
        if not source.is_file():continue
        target=work/source.relative_to(ROOT/'models')
        target.parent.mkdir(parents=True,exist_ok=True)
        try:text=source.read_text('utf-8')
        except UnicodeError:shutil.copy2(source,target);continue
        for old,new in replacements.items():text=text.replace(old,new)
        # Forward slashes are valid on both Windows and POSIX.
        if '__' not in text or source.suffix in {'.py','.ps1','.yaml','.yml','.sh'}:
            for prefix in replacements.values():
                text=text.replace(prefix+'\\\\',prefix+'/').replace(prefix+'\\',prefix+'/')
        if source.suffix=='.py':ast.parse(text)
        target.write_text(text,encoding='utf-8')
        count+=1
    print(f'Configured {count} files in {work}')

if __name__=='__main__':main()
