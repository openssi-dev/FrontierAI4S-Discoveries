"""Read schedule state and rebuild a runnable controller from fresh observer fits."""

import argparse
from pathlib import Path
import shutil
import zipfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('released_package', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--schedule-only', action='store_true')
    parser.add_argument('--fit', type=Path)
    args = parser.parse_args()
    archive_path = args.released_package / 'checkpoint.zip'
    if args.schedule_only:
        with zipfile.ZipFile(archive_path) as archive:
            with archive.open('flux-residual.npz') as source:
                from io import BytesIO
                with np.load(BytesIO(source.read())) as residual:
                    np.savez(args.output, mu=residual['target_mean'], projection=residual['target_projection'])
        return
    if args.fit is None:
        parser.error('--fit is required when exporting a controller')
    args.output.mkdir(parents=True)
    for name in ('infer.sh', 'runner.py'):
        shutil.copy2(args.released_package / name, args.output / name)
    replacements = {'flux-model.npz': args.fit / 'flux' / 'flux-model.npz',
                    'flux-residual.npz': args.fit / 'residual' / 'flux-residual.npz'}
    with zipfile.ZipFile(archive_path) as original:
        with zipfile.ZipFile(args.output / 'checkpoint.zip', 'w', compression=zipfile.ZIP_DEFLATED) as result:
            for item in original.infolist():
                if item.filename in replacements:
                    result.write(replacements[item.filename], item.filename)
                else:
                    result.writestr(item, original.read(item))
    (args.output / 'README.md').write_text(
        '# Refitted flux observer\n\nUses the released controller and gap design with newly fitted flux weights.\n'
    )


if __name__ == '__main__':
    main()
