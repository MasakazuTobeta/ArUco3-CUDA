# SPDX-License-Identifier: Apache-2.0
"""Render independently seeded video frames with mixed marker sizes and lighting."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from border_corpus import SQUARE, dictionary_grids, render


def generate(output, width, seed, noise_scale=1.):
    height = width * 9 // 16
    output.mkdir(exist_ok=False, parents=True)
    grids = dictionary_grids()
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:height, :width]
    scenes = []
    for index in range(36):
        image = (np.zeros((height, width), np.float64) + rng.uniform(118, 229)
                 + rng.uniform(-.018, .018) * (x - width / 2)
                 + rng.uniform(-.012, .012) * (y - height / 2))
        if index % 6 == 0:
            cv2.rectangle(image, (20, 80), (width - 30, 94), 40, -1)
        count = (0, 1, 4, 2, 3, 5)[index % 6]
        markers = []
        for position, slot in enumerate(rng.choice(6, count, replace=False)):
            center = np.array([((int(slot) % 3) + .5) * width / 3,
                               ((int(slot) // 3) + .5) * height / 2])
            center += rng.uniform(-.035, .035, 2) * height
            side = float(rng.choice([18, 28, 42, 76, 112, 168, 236]))
            angle = rng.uniform(-np.pi, np.pi)
            rotation = np.array([[np.cos(angle), np.sin(angle)],
                                 [-np.sin(angle), np.cos(angle)]])
            corners = (SQUARE + rng.normal(0, .03, (4, 2))) @ rotation * side + center
            marker_id = int(rng.integers(32))
            lighting = 'low-gradient' if position % 3 == 1 else 'normal'
            render(image, corners, grids[marker_id], lighting)
            markers.append(dict(id=marker_id, corners_px=corners.flatten().tolist()))
        if index % 4:
            image = cv2.GaussianBlur(image, (7, 7), (0, .55, .85, 1.15)[index % 4])
        if index % 3:
            image += rng.normal(0, noise_scale * (index % 3 + 1), image.shape)
        name = f'sparse-{index:03d}'
        pixels = image.round().clip(0, 255).astype(np.uint8).tobytes()
        data = f'P5\n{width} {height}\n255\n'.encode() + pixels
        filename = name + '.pgm'
        (output / filename).write_bytes(data)
        scenes.append(dict(name=name, path=filename, sha256=hashlib.sha256(data).hexdigest(),
                           markers=markers))
    manifest = dict(dictionary='tag36h11', seed=seed, scenes=scenes)
    if noise_scale != 1.:
        manifest['noise_scale'] = noise_scale
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--width', type=int, choices=(1280, 1920), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--noise-scale', type=float, default=1.,
                        help='multiply the original image noise standard deviation')
    args = parser.parse_args()
    if not np.isfinite(args.noise_scale) or args.noise_scale < 0:
        parser.error('noise scale must be finite and nonnegative')
    generate(args.output, args.width, args.seed, args.noise_scale)
