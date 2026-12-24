"""Content-addressed, atomic caches for raw detections and jersey scores."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class StageCache:
    def __init__(self, root, stage, settings, refresh):
        metadata = json.dumps(settings, sort_keys=True)
        identity = hashlib.sha256(metadata.encode()).hexdigest()
        self.path = Path(root) / stage / identity
        self.path.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh
        self.hits = self.misses = 0
        self.write(self.path / 'settings.json', settings)

    @staticmethod
    def write(path, data):
        with NamedTemporaryFile('w', dir=path.parent, delete=False) as stream:
            try:
                json.dump(data, stream, allow_nan=False)
                stream.close()
                os.replace(stream.name, path)
            finally:
                Path(stream.name).unlink(missing_ok=True)

    def get(self, key, compute):
        path = self.path / f'{key}.json'
        if path.exists() and not self.refresh:
            try:
                data = json.loads(path.read_text())
                self.hits += 1
                return data
            except (ValueError, OSError):
                pass
        value = compute()
        self.write(path, value)
        self.misses += 1
        return value
