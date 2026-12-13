# SPDX-License-Identifier: Apache-2.0
"""Derive ordered, photometric-only development frames from a checked manifest.

Usage: python3 tools/apriltag_augment.py INPUT/manifest.json OUTPUT --seed 42
Only use disclosed development manifests. This tool does not select a data split.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import tempfile
from pathlib import Path

MAX_PIXELS = 64 * 1024 * 1024
MAX_HEADER_BYTES = 65536


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_gray8(data, max_pixels=MAX_PIXELS):
    """Read bounded binary PGM, preserving raster whitespace as pixel data."""
    position = 0
    tokens = []
    while len(tokens) < 4:
        if position >= len(data):
            raise ValueError('incomplete PGM header')
        value = data[position]
        if value == 35:
            end = data.find(b'\n', position)
            if end < 0:
                raise ValueError('unterminated PGM comment')
            position = end + 1
        elif value in b' \t\r\n\v\f':
            position += 1
        else:
            end = position
            while end < len(data) and data[end] not in b' \t\r\n\v\f':
                end += 1
            tokens.append(data[position:end])
            position = end
    return parse_raster(data, tokens, position, max_pixels)


def parse_raster(data, tokens, position, max_pixels=MAX_PIXELS):
    if tokens[0] != b'P5' or tokens[3] != b'255':
        raise ValueError('expected binary Gray8 PGM (P5, maxval 255)')
    width, height = int(tokens[1]), int(tokens[2])
    if min(width, height) < 1 or width * height > max_pixels:
        raise ValueError('PGM dimensions outside limits')
    if position >= len(data) or data[position] not in b' \t\r\n\v\f':
        raise ValueError('missing PGM raster separator')
    position = raster_start(data, position, width * height)
    pixels = data[position:]
    if len(pixels) != width * height:
        raise ValueError('PGM raster size mismatch')
    return width, height, pixels


def raster_start(data, position, count):
    # A CR separator followed by an LF-valued first pixel is valid too.
    remaining = len(data) - position
    if remaining == count + 1:
        return position + 1
    if remaining == count + 2 and data[position:position + 2] == b'\r\n':
        return position + 2
    raise ValueError('PGM raster size mismatch')


def validate_manifest(manifest):
    if not isinstance(manifest, dict):
        raise ValueError('manifest must be an object')
    if manifest.get('dictionary') != 'DICT_APRILTAG_36h11':
        raise ValueError('expected DICT_APRILTAG_36h11')
    scenes = manifest.get('scenes')
    if not isinstance(scenes, list) or not scenes:
        raise ValueError('expected nonempty ordered scenes')
    for scene in scenes:
        validate_scene(scene)
    names = [scene.get('name') for scene in scenes]
    if len(set(names)) != len(names):
        raise ValueError('duplicate scene names')
    return scenes


def validate_scene(scene):
    if not isinstance(scene, dict):
        raise ValueError('scene must be an object')
    validate_name(scene.get('name'))
    if not isinstance(scene.get('markers', []), list):
        raise ValueError('markers must be a list')
    if not isinstance(scene.get('path'), str) or not scene['path']:
        raise ValueError('scene must have an image path')
    checksum = scene.get('sha256')
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise ValueError('scene must have a SHA-256 checksum')
    for marker in scene.get('markers', []):
        validate_marker(marker)


def validate_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError('expected nonempty scene names')


def validate_marker(marker):
    if not isinstance(marker, dict):
        raise ValueError('marker must be an object')
    if type(marker.get('id')) is not int or not 0 <= marker['id'] < 587:
        raise ValueError('marker ID outside tag36h11')
    corners = marker.get('corners_px')
    if not isinstance(corners, list) or len(corners) != 8:
        raise ValueError('expected eight corner coordinates')
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in corners):
        raise ValueError('corner coordinates must be finite numbers')


def checked_frame(root, scene, max_pixels=MAX_PIXELS):
    path = root / scene['path']
    if path.stat().st_size > max_pixels + MAX_HEADER_BYTES:
        raise ValueError('input file exceeds byte limit')
    data = path.read_bytes()
    if digest(data) != scene['sha256']:
        raise ValueError(f'input checksum mismatch: {path}')
    width, height, pixels = read_gray8(data, max_pixels)
    if 'gray_sha256' in scene and digest(pixels) != scene['gray_sha256']:
        raise ValueError(f'input Gray8 checksum mismatch: {path}')
    if 'width' in scene and scene['width'] != width:
        raise ValueError('scene width mismatch')
    if 'height' in scene and scene['height'] != height:
        raise ValueError('scene height mismatch')
    return width, height, pixels


def augment_pixels(pixels, seed, ordinal, exposure, noise):
    rng = random.Random(f'apriltag-photometric-v1:{seed}:{ordinal}')
    offset = rng.randint(-exposure, exposure)
    table = [min(255, max(0, value + offset)) for value in range(256)]
    exposed = pixels.translate(bytes(table))
    return bytes(min(255, max(0, value + rng.randint(-noise, noise)))
                 for value in exposed)


def derive(manifest_path, output, seed=42, exposure=20, noise=3, max_pixels=MAX_PIXELS):
    if type(seed) is not int or not 0 <= seed < 2 ** 64:
        raise ValueError('seed must be an unsigned 64-bit integer')
    if any(type(value) is not int or not 0 <= value <= 255 for value in (exposure, noise)):
        raise ValueError('exposure and noise must be integers in [0, 255]')
    if type(max_pixels) is not int or max_pixels < 1:
        raise ValueError('max_pixels must be a positive integer')
    source = manifest_path.read_bytes()
    manifest = json.loads(source)
    scenes = validate_manifest(manifest)
    # Validate every source before creating output; originals are never written.
    for scene in scenes:
        checked_frame(manifest_path.parent, scene, max_pixels)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'complete'
        staging.mkdir()
        result = write_derived(manifest_path.parent, staging, manifest, source,
                               seed, exposure, noise, max_pixels)
        # Publish only a complete manifest and all frames on the same filesystem.
        staging.rename(output)
    return result


def write_derived(root, output, manifest, source, seed, exposure, noise, max_pixels=MAX_PIXELS):
    result = copy.deepcopy(manifest)
    scenes = manifest['scenes']
    for ordinal, scene in enumerate(result['scenes']):
        width, height, pixels = checked_frame(root, scenes[ordinal], max_pixels)
        pixels = augment_pixels(pixels, seed, ordinal, exposure, noise)
        data = f'P5\n{width} {height}\n255\n'.encode('ascii') + pixels
        name = f'frame-{ordinal:08d}.pgm'
        (output / name).write_bytes(data)
        scene.update(path=name, sha256=digest(data))
        if 'gray_sha256' in scene:
            scene['gray_sha256'] = digest(pixels)
    result['augmentation'] = {'algorithm': 'apriltag-photometric-v1', 'seed': seed,
                              'exposure': exposure, 'noise': noise,
                              'source_manifest_sha256': digest(source),
                              'source_frames': [{'path': s['path'], 'sha256': s['sha256']}
                                                for s in scenes]}
    (output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--exposure', type=int, default=20)
    parser.add_argument('--noise', type=int, default=3)
    parser.add_argument('--max-pixels', type=int, default=MAX_PIXELS)
    args = parser.parse_args()
    derive(args.manifest, args.output, args.seed, args.exposure, args.noise, args.max_pixels)


if __name__ == '__main__':
    main()
