# SPDX-License-Identifier: Apache-2.0
"""Render a mixed-contrast small-print video for the ordered CPU detector."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def write_frame(output, name, gray, markers, clip, frame, absent_ids):
    height, width = gray.shape
    pixels = f'P5\n{width} {height}\n255\n'.encode() + gray.tobytes()
    path = name + '.pgm'
    (output / path).write_bytes(pixels)
    return dict(name=name, path=path, sha256=hashlib.sha256(pixels).hexdigest(),
                markers=markers, clip=clip, frame_index=frame, must_be_absent_ids=absent_ids)


def digital_corners(x, y, side):
    return [x - .5, y - .5, x + side - .5, y - .5,
            x + side - .5, y + side - .5, x - .5, y + side - .5]


def generate_raster(output, dictionary):
    """Alternate entry and removal of a weak print beside a persistent dark print."""
    scenes = []
    for index in range(96):
        gray = np.full((480, 640), 218, dtype=np.uint8)
        x_strong, y_strong = 92 + index % 3, 128 - index % 5
        gray[y_strong:y_strong + 40, x_strong:x_strong + 40] = cv2.aruco.generateImageMarker(
            dictionary, 90, 40)
        markers = [dict(id=90, corners_px=digital_corners(x_strong, y_strong, 40))]
        visible = index % 8 not in (0, 7)
        if visible:
            side = (20, 22, 24, 26, 30, 32)[index // 8 % 6]
            dark = (139, 149, 159, 169, 179, 189, 199)[index // 4 % 7]
            x, y = 413 + index % 10, 308 + (index % 10) // 2
            gray[y - 3:y + side + 3, x - 3:x + side + 3] = 255
            marker = cv2.aruco.generateImageMarker(dictionary, 237, side)
            gray[y:y + side, x:x + side] = np.where(marker, 255, dark)
            markers.append(dict(id=237, corners_px=digital_corners(x, y, side),
                                first_visible_frame=1, track='weak'))
        scenes.append(write_frame(output, f'ink-{index:03}', gray, markers,
                                  index // 8, index % 8, [] if visible else [237]))
    return dict(scenes=scenes)


def project_print(gray, dictionary, position, side, marker_id, dark, white, angle, perturbation):
    """Project a print and its bright quiet zone into the image."""
    source = np.array([[0, 0], [80, 0], [80, 80], [0, 80]], np.float32) - .5
    half_side = side / 2.
    template = np.array([[-half_side, -half_side], [half_side, -half_side],
                         [half_side, half_side], [-half_side, half_side]])
    c, s = np.cos(angle), np.sin(angle)
    corners = template @ np.array([[c, s], [-s, c]]) + np.array(position) + perturbation
    transform = cv2.getPerspectiveTransform(source, corners.astype(np.float32))

    padded = np.pad(cv2.aruco.generateImageMarker(dictionary, marker_id, 80),
                    8, constant_values=255)
    pixels = np.where(padded, white, dark).astype(np.uint8)
    outer = np.array([[-8, -8], [87, -8], [87, 87], [-8, 87]], np.float32).reshape(1, 4, 2)
    projected = cv2.perspectiveTransform(outer, transform).reshape(4, 2)
    left, top = np.floor(projected.min(0) - 3).astype(int)
    right, bottom = np.ceil(projected.max(0) + 4).astype(int)
    crop = gray[top:bottom, left:right]
    translation = np.array([[1., 0., -left], [0., 1., -top], [0., 0., 1.]])
    padding = np.array([[1., 0., -8.], [0., 1., -8.], [0., 0., 1.]])
    cv2.warpPerspective(pixels, translation @ transform @ padding, (crop.shape[1], crop.shape[0]),
                        crop, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    return corners


def generate_optical(output, dictionary, seed):
    """Render independent clips with rotation, perspective, blur and read noise."""
    rng = np.random.default_rng(seed)
    scenes = []
    for clip in range(16):
        width, height = (641, 479) if clip % 2 else (640, 480)
        background = int(rng.integers(183, 233))
        weak_side = float(rng.uniform(21, 44))
        contrast = float(rng.uniform(38, 125))
        angle = float(rng.uniform(-.9, .9))
        ids = rng.choice(587, size=3, replace=False)
        variant = clip % 4
        for frame in range(8):
            gray = np.full((height, width), background, dtype=np.uint8)
            entries = [(117 + frame * .45, 144 - frame * .2, 49, int(ids[0]), 32, 244, angle * .5)]
            if frame in (1, 2, 3, 5, 6, 7):
                entries.append((450 - frame * 1.2, 286 + frame * .65, weak_side, int(ids[1]),
                                max(60, 252 - contrast), 252, angle))
            if frame in (5, 6, 7) and variant == 3:
                entries.append((382 + frame * 1.1, 320 + frame * .22, 21., int(ids[2]),
                                152, 253, -angle * .8))
            markers = []
            for position, (x, y, side, marker_id, dark, white, rotation) in enumerate(entries):
                if variant == 0:
                    x, y, side = int(x) - .5, int(y) - .5, int(side)
                    rotation = (position + clip) % 4 * np.pi / 2
                perturbation = (rng.normal(0, side * .021, (4, 2)) if variant > 1
                                else np.zeros((4, 2)))
                corners = project_print(gray, dictionary, (x, y), side, marker_id, round(dark),
                                        white, rotation, perturbation)
                first = 0 if position == 0 else (1 if frame < 4 else 5)
                markers.append(dict(id=marker_id, corners_px=corners.reshape(-1).tolist(),
                                    track=f'print-{position}', first_visible_frame=first))
            if variant >= 2:
                gray = cv2.GaussianBlur(gray, (5, 5), .65 if variant == 2 else .9)
            if variant == 3:
                gray = np.rint(gray + rng.normal(0, .76, gray.shape)).clip(0, 255).astype(np.uint8)
            absent = [int(marker_id) for marker_id in ids
                      if not any(tag['id'] == marker_id for tag in markers)]
            scenes.append(write_frame(output, f'mixed-optics-{clip:03}-{frame:02}', gray,
                                      markers, clip, frame, absent))
    return dict(seed=seed, scenes=scenes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, help='Use this seed for optical clips')
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error('seed must be nonnegative')
    args.output.mkdir(exist_ok=False)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    manifest = (generate_raster(args.output, dictionary) if args.seed is None
                else generate_optical(args.output, dictionary, args.seed))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
