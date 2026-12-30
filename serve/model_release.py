"""Conservative fingerprint for repeat-scan comparisons: weights, preprocessing and runtime."""
import hashlib
from pathlib import Path


def fingerprint(checkpoints='checkpoints'):
    weights=sorted(Path(checkpoints).glob('*.pt'))
    if not weights:
        return 'unversioned'
    digest=hashlib.sha256()
    source=Path(__file__).parent
    for path in [source/'analyzer.py',source/'schema.py',source/'lighting.py',source/'skin_reader.py',*weights]:
        before=path.stat()
        digest.update(path.name.encode())
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(2*1024*1024),b''):
                digest.update(chunk)
        after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise RuntimeError('Model bundle changed during initialization; restart with immutable weights.')
    import torch
    import cv2
    import timm
    from serve import config
    if config.SKIN_READER:      # same files, other scores: a switched-on reader is another release
        digest.update(b'skin_reader=1')
    digest.update((torch.__version__+'|'+cv2.__version__+'|'+timm.__version__).encode())
    return 'bundle-'+digest.hexdigest()[:24]
