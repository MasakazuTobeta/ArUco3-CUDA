# SPDX-License-Identifier: Apache-2.0
"""Derive ordered, photometric-only development frames from a checked manifest.

Usage: python3 tools/apriltag_augment.py INPUT/manifest.json OUTPUT --seed 42
Use disclosed development manifests for ArUco and AprilTag.
"""
import argparse
import copy
import hashlib
import io
import json
import math
import random
import re
import tempfile
from pathlib import Path

MAX_PIXELS = 64 * 1024 * 1024
MAX_HEADER_BYTES = 65536
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
DICTIONARY_SIZES = {
    **{f'DICT_{side}X{side}_{count}': count
       for side in range(4, 8) for count in (50, 100, 250, 1000)},
    'DICT_ARUCO_MIP_36h12': 250,
    'DICT_ARUCO_ORIGINAL': 1024,
    'DICT_APRILTAG_16h5': 30,
    'DICT_APRILTAG_25h9': 35,
    'DICT_APRILTAG_36h10': 2320,
    'DICT_APRILTAG_36h11': 587,
}
RESERVED_SPLITS = {'eval', 'evaluation', 'full', 'held', 'heldout', 'holdout', 'test', 'validation'}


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


def read_png_gray8(data, max_pixels):
    if data[24:26] != b'\x08\x00':
        raise ValueError('expected grayscale 8-bit PNG')
    try:
        from PIL import Image
    except ImportError as error:
        raise ValueError('Pillow is required for PNG input') from error
    with Image.open(io.BytesIO(data), formats=('PNG',)) as image:
        width, height = image.size
        if width * height > max_pixels:
            raise ValueError('PNG dimensions outside limits')
        if image.mode != 'L' or image.n_frames != 1:
            raise ValueError('expected one grayscale 8-bit PNG frame')
        return width, height, image.tobytes()


def check_development_split(record):
    for key in ('split', 'partition'):
        if key not in record:
            continue
        value = record[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{key} must be a nonempty string')
        if RESERVED_SPLITS.intersection(re.split(r'[^a-z0-9]+', value.lower())):
            raise ValueError(f'expected development input, found {key} {value!r}')


def dictionary_size(dictionary):
    if isinstance(dictionary, str):
        name = 'DICT_APRILTAG_' + dictionary[3:] if dictionary.startswith('tag') else dictionary
        if name in DICTIONARY_SIZES:
            return DICTIONARY_SIZES[name]
    raise ValueError(f'unsupported dictionary: {dictionary!r}')


def validate_manifest(manifest):
    if not isinstance(manifest, dict):
        raise ValueError('manifest must be an object')
    check_development_split(manifest)
    count = dictionary_size(manifest.get('dictionary'))
    scenes = manifest.get('scenes')
    if not isinstance(scenes, list) or not scenes:
        raise ValueError('expected nonempty ordered scenes')
    for scene in scenes:
        validate_scene(scene, count)
    names = [scene.get('name') for scene in scenes]
    if len(set(names)) != len(names):
        raise ValueError('duplicate scene names')
    return scenes


def validate_scene(scene, count=DICTIONARY_SIZES['DICT_APRILTAG_36h11']):
    if not isinstance(scene, dict):
        raise ValueError('scene must be an object')
    check_development_split(scene)
    validate_name(scene.get('name'))
    if not isinstance(scene.get('path'), str) or not scene['path']:
        raise ValueError('scene must have an image path')
    checksum = scene.get('sha256')
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise ValueError('scene must have a SHA-256 checksum')
    if 'dictionary' in scene:
        count = dictionary_size(scene['dictionary'])
    for key in ('markers', 'partial_markers'):
        markers = scene.get(key, [])
        if not isinstance(markers, list):
            raise ValueError(f'{key} must be a list')
        for marker in markers:
            validate_marker(marker, count)


def validate_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError('expected nonempty scene names')


def validate_marker(marker, count):
    if not isinstance(marker, dict):
        raise ValueError('marker must be an object')
    if 'dictionary' in marker:
        count = dictionary_size(marker['dictionary'])
    if type(marker.get('id')) is not int or not 0 <= marker['id'] < count:
        raise ValueError('marker ID outside dictionary')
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
    decoder = read_png_gray8 if data.startswith(PNG_SIGNATURE) else read_gray8
    width, height, pixels = decoder(data, max_pixels)
    if 'gray_sha256' in scene and digest(pixels) != scene['gray_sha256']:
        raise ValueError(f'input Gray8 checksum mismatch: {path}')
    for key, expected in (('width', width), ('height', height),
                          ('width_px', width), ('height_px', height)):
        if scene.get(key, expected) != expected:
            raise ValueError(f'scene {key} mismatch')
    return width, height, pixels


def augment_pixels(pixels, seed, ordinal, exposure, noise):
    rng = random.Random(f'apriltag-photometric-v1:{seed}:{ordinal}')
    offset = rng.randint(-exposure, exposure)
    table = [min(255, max(0, value + offset)) for value in range(256)]
    exposed = pixels.translate(bytes(table))
    return bytes(min(255, max(0, value + rng.randint(-noise, noise)))
                 for value in exposed)


def derive(manifest_path, output, seed=42, exposure=20, noise=3, max_pixels=MAX_PIXELS,
           variants=1):
    if type(seed) is not int or not 0 <= seed < 2 ** 64:
        raise ValueError('seed must be an unsigned 64-bit integer')
    if any(type(value) is not int or not 0 <= value <= 255 for value in (exposure, noise)):
        raise ValueError('exposure and noise must be integers in [0, 255]')
    if type(max_pixels) is not int or max_pixels < 1:
        raise ValueError('max_pixels must be a positive integer')
    if type(variants) is not int or variants < 1:
        raise ValueError('variants must be a positive integer')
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
                               seed, exposure, noise, max_pixels, variants)
        # Publish only a complete manifest and all frames on the same filesystem.
        staging.rename(output)
    return result


def write_derived(root, output, manifest, source, seed, exposure, noise, max_pixels, variants):
    result = dict(manifest)
    scenes = manifest['scenes']
    derived = [None] * (len(scenes) * variants)
    for ordinal, source_scene in enumerate(scenes):
        width, height, pixels = checked_frame(root, source_scene, max_pixels)
        header = f'P5\n{width} {height}\n255\n'.encode('ascii')
        for variant in range(variants):
            index = variant * len(scenes) + ordinal
            scene = copy.deepcopy(source_scene)
            if variants > 1:
                scene['name'] = f'variant-{variant + 1}:{scene["name"]}'
            augmented = augment_pixels(pixels, seed, index, exposure, noise)
            derived[index] = write_frame(output, scene, index, header, augmented)
    result['scenes'] = derived
    result['augmentation'] = {'algorithm': 'apriltag-photometric-v1', 'seed': seed,
                              'exposure': exposure, 'noise': noise,
                              'source_manifest_sha256': digest(source),
                              'source_frames': [{'path': s['path'], 'sha256': s['sha256']}
                                                for s in scenes]}
    if variants > 1:
        result['augmentation']['variants'] = variants
    (output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def write_frame(output, scene, index, header, pixels):
    data = header + pixels
    name = f'frame-{index:08d}.pgm'
    (output / name).write_bytes(data)
    scene.update(path=name, sha256=digest(data))
    if 'gray_sha256' in scene:
        scene['gray_sha256'] = digest(pixels)
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--exposure', type=int, default=20)
    parser.add_argument('--noise', type=int, default=3)
    parser.add_argument('--max-pixels', type=int, default=MAX_PIXELS)
    parser.add_argument('--variants', type=int, default=1)
    args = parser.parse_args()
    derive(args.manifest, args.output, args.seed, args.exposure, args.noise, args.max_pixels,
           args.variants)


if __name__ == '__main__':
    main()
