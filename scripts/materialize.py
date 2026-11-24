#!/usr/bin/env python3
"""Restore and verify a submitted package from its pinned artifact manifest."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
from urllib.parse import quote


def contained(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or not name.parts or '..' in name.parts:
        raise ValueError(f'Unsafe manifest path: {relative}')
    target = root.joinpath(*name.parts)
    target.resolve().relative_to(root.resolve())
    return target


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(url, target):
    partial = target.with_name(target.name + '.partial')
    subprocess.run(
        ['curl', '--fail', '--location', '--silent', '--show-error',
         '--retry', '3', '--continue-at', '-', '--output', str(partial), url],
        check=True,
    )
    return partial


def restore(method, output):
    manifest = json.loads((method / '.archive' / 'assets.json').read_text())
    archive = quote(manifest['archive'], safe='/')
    revision = quote(manifest['revision'], safe='')
    base = f'https://huggingface.co/datasets/{archive}/resolve/{revision}/'
    output.mkdir(parents=True, exist_ok=True)
    directories = []
    for entry in manifest['entries']:
        target = contained(output, entry['name'])
        if entry['kind'] == 'directory':
            target.mkdir(parents=True, exist_ok=True)
            directories.append((target, entry['mode']))
            continue
        if entry['kind'] != 'file':
            raise ValueError(f'Unsupported entry kind: {entry["kind"]}')
        record = entry['stored']
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            candidate = target
        else:
            local_name = '.archive/agent-readme.md' if entry['name'] == 'README.md' else entry['name']
            local = contained(method, local_name)
            if local.is_file():
                candidate = target.with_name(target.name + '.partial')
                if candidate.exists():
                    raise FileExistsError(candidate)
                shutil.copyfile(local, candidate)
            else:
                print(f'Downloading {entry["name"]}', flush=True)
                candidate = fetch(base + quote(record['path'], safe='/'), target)
        if candidate.stat().st_size != record['bytes'] or file_hash(candidate) != record['sha256']:
            raise ValueError(f'Size or checksum mismatch: {candidate}')
        if candidate != target:
            os.replace(candidate, target)
        target.chmod(entry['mode'])
    for path, mode in reversed(directories):
        path.chmod(mode)

    expected = {entry['name'] for entry in manifest['entries']}
    paths = sorted(output.rglob('*'))
    if {path.relative_to(output).as_posix() for path in paths} != expected:
        raise ValueError(f'Unexpected files in {output}. Use a dedicated output directory.')
    fingerprint = hashlib.sha256()
    for path in paths:
        fingerprint.update(path.relative_to(output).as_posix().encode() + b'\0')
        if path.is_file():
            fingerprint.update(str(stat.S_IMODE(path.stat().st_mode)).encode())
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 << 20), b''):
                    fingerprint.update(block)
    if fingerprint.hexdigest() != manifest['fingerprint']:
        raise ValueError(f'Archive fingerprint mismatch: {output}')
    print(f'Verified {output}: {fingerprint.hexdigest()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', type=Path, help='Solution directory containing .archive/assets.json')
    parser.add_argument('output', type=Path, help='Dedicated folder for the restored package')
    args = parser.parse_args()
    restore(args.method.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
