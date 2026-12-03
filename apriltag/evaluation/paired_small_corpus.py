# SPDX-License-Identifier: Apache-2.0
"""Add a spatially separate small print to each positive small-corpus scene."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def center(marker):
    return np.asarray(marker['corners_px']).reshape(4, 2).mean(axis=0)


def pixels(root, scene):
    data = (root / scene['path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != scene['sha256']:
        raise ValueError(f"input digest mismatch for {scene['name']}")
    width, height = scene['width_px'], scene['height_px']
    header = f'P5\n{width} {height}\n255\n'.encode()
    if not data.startswith(header):
        raise ValueError(f"expected binary Gray8 from small_corpus.py in {scene['path']}")
    return np.frombuffer(data, dtype=np.uint8, offset=len(header)).reshape(height, width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=567294)
    args = parser.parse_args()
    source = args.manifest.parent
    scenes = json.loads(args.manifest.read_text())['scenes']
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('output directory must be empty')
    rng = np.random.default_rng(args.seed)
    paired = []
    for first in scenes:
        image = pixels(source, first).copy()
        markers = first['markers'].copy()
        if markers:
            first_center = center(markers[0])
            candidates = [scene for scene in scenes if scene['markers'] and
                          scene['background'] == first['background'] and
                          np.linalg.norm(center(scene['markers'][0]) - first_center) > 90]
            other = candidates[rng.integers(len(candidates))]
            corners = np.asarray(other['markers'][0]['corners_px']).reshape(4, 2)
            x, y = (corners.min(axis=0) - 16).astype(int)
            right, bottom = (corners.max(axis=0) + 17).astype(int)
            image[y:bottom, x:right] = pixels(source, other)[y:bottom, x:right]
            markers.extend(other['markers'])
        height, width = image.shape
        data = f'P5\n{width} {height}\n255\n'.encode() + image.tobytes()
        (args.output / first['path']).write_bytes(data)
        paired.append(dict(first, markers=markers, sha256=hashlib.sha256(data).hexdigest()))
    (args.output / 'manifest.json').write_text(json.dumps(dict(dictionary='tag36h11', scenes=paired)))


if __name__ == '__main__':
    main()
