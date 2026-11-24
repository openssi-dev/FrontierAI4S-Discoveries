"""Development-only Triton cache for filesystems that reject cross-directory rename."""
import os
import tempfile
from pathlib import Path
from triton.runtime.cache import FileCacheManager


class AdjacentFileCacheManager(FileCacheManager):
    def put(self, data, filename, binary=True):
        binary = isinstance(data, bytes)
        if not binary:
            data = str(data)
        assert self.lock_path is not None
        destination = Path(self._make_path(filename))
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.triton-write-', dir=destination.parent)
        try:
            with os.fdopen(fd, 'wb' if binary else 'w') as stream:
                stream.write(data)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return str(destination)
