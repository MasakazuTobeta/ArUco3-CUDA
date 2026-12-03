# SPDX-License-Identifier: Apache-2.0
"""Render the two labelled printed-board sequences against marker-free photos."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from weak_gradient_corpus import CODEBOOK, draw, grids_from_codebook


def render_board(image, grids, ids, clip, frame, held_out):
    matte = image * .26 + 9
    matte[:, :350] = np.minimum(22, matte[:, :350])
    if frame == 0 or frame == 7:
        return matte if frame == 0 else image, []
    if held_out:
        side, pitch = 160 - 8 * clip, 1.28
        angle = -.09 * (frame - 3) - .12 * clip
        origin = np.array([674 + 9 * frame, 341 - 12 * frame])
    else:
        side, pitch = 145 + 4 * clip, 1.25
        angle = .06 * (frame - 2) + .13 * clip
        origin = np.array([688 - 24 * frame, 303 + 16 * frame])
    u = np.array([np.cos(angle), np.sin(angle)]) * side
    v = np.array([-np.sin(angle), np.cos(angle)]) * side * .9

    def project(x, y):
        return origin + x * u + y * v

    paper = [project(-.5, -.45), project(3.9, -.3), project(3.9, 2.7), project(-.5, 2.6)]
    cv2.fillConvexPoly(matte, np.rint(paper).astype('i4'), 235 - 4 * clip)
    markers = []

    def place(tag, quad, contrast):
        quad = np.asarray(quad, dtype=np.float32)
        draw(matte, grids[tag], quad, contrast)
        markers.append(dict(id=int(tag), corners_px=quad.ravel().tolist()))

    for j in range(1 if frame == 1 else 5):
        x, y = (j % 3) * pitch, (j // 3) * pitch
        place(ids[clip * 6 + j], [project(x, y), project(x + 1, y),
                                  project(x + 1, y + 1), project(x, y + 1)], 213 - 4 * clip)
    if 3 <= frame <= 5:
        x, y = 158 + 70 * (frame - 3), 165 + 35 * clip
        matte[y-9:y+67, x-9:x+67] = 232
        place(ids[clip * 6 + 5], [(x-.5, y-.5), (x+55.5, y-.5),
                                  (x+55.5, y+55.5), (x-.5, y+55.5)], 210)
    return matte, markers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('background_manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split', choices=('development', 'holdout'), required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output must be empty')
    args.output.mkdir(parents=True, exist_ok=True)
    held_out = args.split == 'holdout'
    seed = 98263317 if held_out else 63410309
    grids = grids_from_codebook(CODEBOOK)
    ids = np.random.default_rng(seed).choice(len(grids), 19, replace=False)
    sources = json.loads(args.background_manifest.read_bytes())['scenes']
    photos = [s for s in sources if not s.get('markers') and not s.get('partial_markers')]
    if len(photos) < 6:
        parser.error('at least six marker-free background photos are required')
    scenes, seen = [], set()
    for clip in range(3):
        source = photos[-1-clip if held_out else clip]
        photo = args.background_manifest.parent / source['path']
        if hashlib.sha256(photo.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError(f'background digest mismatch: {photo}')
        image = cv2.resize(cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE), (1600, 1080)).astype('f4')
        for frame in range(8):
            matte, markers = render_board(image, grids, ids, clip, frame, held_out)
            name = f'clip{clip}-{frame}'
            path = args.output / (name + '.pgm')
            if not cv2.imwrite(str(path), matte.round().clip(0, 255).astype('u1')):
                raise OSError(f'failed to write {path}')
            present = {m['id'] for m in markers}
            scenes.append(dict(name=name, path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               markers=markers, must_be_absent_ids=sorted(seen - present)))
            seen.update(present)
    (args.output / 'manifest.json').write_text(json.dumps(dict(dictionary='tag36h11', seed=seed, scenes=scenes)))


if __name__ == '__main__':
    main()
