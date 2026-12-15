import hashlib
from pathlib import Path
from urllib.request import urlopen

base = ('https://huggingface.co/datasets/Francesco/chess-pieces-mjzgj/resolve/'
        'f9dfc9f71ce1151ab14f059eb4ed337a8bc993fb/data/')
for split, suffix, digest in [
    ('train','bcd13d50cd74d2c1','4afd19fc9d9524306eb07d4a9a63172f5857fbe2f38d06dae2ce832efacc1b8a'),
    ('test','0b2f1390889e6971','c9be4e9ed5d5f63ed1a624fe0d7db0bc5257e30aec1e3eca29273bad492ed1c4')]:
    with urlopen(f'{base}{split}-00000-of-00001-{suffix}.parquet', timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Checksum mismatch: '+split)
    Path(split+'.parquet').write_bytes(data)
