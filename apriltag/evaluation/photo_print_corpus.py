# SPDX-License-Identifier: Apache-2.0
"""Render small, rotating tag36h11 prints on held-out industrial photographs."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from border_corpus import dictionary_grids, render
from industrial_corpus import PHOTO_MANIFEST, moving_quad


def generate(manifest, output, seed):
    contents = manifest.read_bytes()
    if hashlib.sha256(contents).hexdigest() != PHOTO_MANIFEST:
        raise ValueError('unexpected industrial photo manifest')
    grids = dictionary_grids()
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=True)
    scenes = []
    for photo, row in enumerate(json.loads(contents)['scenes'][1::2]):
        path = manifest.parent / row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'photo checksum mismatch for {path}')
        background = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (697, 533))
        background = 100 + .48 * cv2.GaussianBlur(background, (5, 5), 1.2)
        ids = rng.integers(32, size=4)
        for frame in range(12):
            image = background[frame:481 + frame, 2 * frame:641 + 2 * frame].copy()
            markers = []
            for tag in range((0, 1, 4, 3, 3, 2)[frame % 6]):
                center = np.array([112 + 125 * tag, 100 + (tag % 2) * 193])
                center = center + rng.uniform(-18, 18, 2)
                side = (28, 46, 60, 98)[(tag + photo) % 4]
                quad = moving_quad(side, center, rng.uniform(-24, 24), 0, np.zeros(2))
                light = 'low-gradient' if (tag + photo) % 3 == 0 else 'normal'
                render(image, quad, grids[ids[tag]], light)
                markers.append(dict(id=int(ids[tag]), corners_px=quad.flatten().tolist()))
            image = cv2.GaussianBlur(image, (5, 5), .7 + .13 * (frame % 4))
            image += rng.normal(0, 1.7, image.shape)
            name = f'photo-{photo}-{frame}'
            data = b'P5\n641 481\n255\n' + image.round().clip(0, 255).astype('uint8').tobytes()
            (output / (name + '.pgm')).write_bytes(data)
            scenes.append(dict(name=name, path=name + '.pgm',
                               sha256=hashlib.sha256(data).hexdigest(), markers=markers))
    (output / 'manifest.json').write_text(json.dumps(dict(seed=seed, scenes=scenes)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='pinned industrial photograph manifest')
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=18474612)
    args = parser.parse_args()
    generate(args.manifest, args.output, args.seed)
