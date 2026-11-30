"""Read-only checks; never installs drivers, changes Docker storage, or downloads weights."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--docker', action='store_true')
    args = parser.parse_args()
    root = Path('/media/mahesh/New Volume')
    if not root.is_mount():
        raise SystemExit('External volume is not mounted')
    print(f'External free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB')
    for program in ['python3','docker','kubectl','kind','helm']:
        print(f'{program}: {shutil.which(program) or "not installed"}')
    if args.docker:
        data = json.loads(subprocess.check_output(['docker','info','--format','{{json .DockerRootDir}}'],text=True))
        if not Path(data).resolve().is_relative_to(root.resolve()):
            raise SystemExit(f'Docker stores images at {data}. Move Docker data to the external volume before building. This script does not modify Docker.')
        print('Docker storage is on the external volume.')


if __name__ == '__main__':
    main()
