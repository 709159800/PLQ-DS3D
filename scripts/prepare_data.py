import sys
from _dispatch import run
if __name__=='__main__':
    run('build_and_validate_inputs.py' if 'optsnd' in sys.argv else 'prepare_dataset.py')
