"""Load exactly one immutable controller archive for this resident process."""
from pathlib import Path
import os
import runpy
import sys
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='tokamak-controller-') as directory:
    root=Path(directory)
    # ZipFile opens one file descriptor: a concurrent atomic publication cannot
    # mix archive versions while this resident process is starting.
    with zipfile.ZipFile(HERE/'checkpoint.zip') as archive:
        archive.extractall(root)
    sys.path.insert(0,str(root))
    os.chdir(root)
    runpy.run_path(str(root/'policy.py'),run_name='__main__')
