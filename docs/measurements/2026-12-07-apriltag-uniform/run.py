# SPDX-License-Identifier: Apache-2.0
"""Compare two built uniform benchmarks using identical generated Gray8 inputs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess


def generate(directory):
    rows = []
    for width, height in [(32, 32), (1280, 720), (3840, 2160)]:
        for gray in (0, 100, 180, 255):
            name = f'{width}x{height}-{gray}.pgm'
            pixels = bytes([gray]) * (width * height)
            rows.append(write_image(directory / name, width, height, pixels))
    pixels = bytearray([100]) * (1280 * 720)
    pixels[360 * 1280 + 640] = 101
    rows.append(write_image(directory / 'nonuniform-one-pixel.pgm', 1280, 720, pixels))
    return rows


def write_image(path, width, height, pixels):
    data = f'P5\n{width} {height}\n255\n'.encode() + pixels
    with path.open('xb') as output:
        output.write(data)
    return dict(path=str(path), width=width, height=height,
                sha256=hashlib.sha256(data).hexdigest())


def timing_row(line, count):
    parts = line.split()
    if len(parts) != 5 or parts[0] != 'ms' or parts[4] != '0':
        raise ValueError('Unexpected output; retain the raw file for investigation')
    index, iteration = map(int, parts[1:3])
    elapsed = float(parts[3])
    if not (0 <= index < count and 0 <= iteration < 20):
        raise ValueError('Unexpected frame or iteration index')
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('Invalid timing sample')
    return index, iteration, elapsed


def validate(raw, images):
    values = [[] for _ in images]
    seen = set()
    for line in raw.splitlines():
        index, iteration, elapsed = timing_row(line, len(images))
        if (index, iteration) in seen:
            raise ValueError('Duplicate timing row')
        seen.add((index, iteration))
        values[index].append(elapsed)
    if len(seen) != 20 * len(images):
        raise ValueError('Missing timing rows')
    return values


def run(args, images, raw_dir):
    measurements = {}
    for repeat in range(6):
        order = ['before', 'after'] if repeat % 2 == 0 else ['after', 'before']
        for mode in ['trim', 'no-trim']:
            for arm in order:
                command = [str(getattr(args, arm)), mode, *[r['path'] for r in images]]
                result = subprocess.run(command, check=False, capture_output=True, text=True)
                path = raw_dir / f'{mode}-{arm}-{repeat}.raw'
                path.write_text(result.stdout)
                path.with_suffix('.stderr').write_text(result.stderr)
                if result.returncode != 0:
                    raise subprocess.CalledProcessError(result.returncode, command)
                values = validate(result.stdout, images)
                measurements.setdefault(f'{mode}-{arm}', []).append(values)
    return measurements


def percentile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    first, last = math.floor(position), math.ceil(position)
    return ordered[first] + (position - first) * (ordered[last] - ordered[first])


def metrics(arm, samples):
    return {f'{arm}_p{p}_ms': statistics.median(percentile(s, p / 100) for s in samples)
            for p in [50, 95, 99]}


def summary(images, measurements):
    rows = []
    for mode in ['trim', 'no-trim']:
        for index, image in enumerate(images):
            before = [v[index] for v in measurements[f'{mode}-before']]
            after = [v[index] for v in measurements[f'{mode}-after']]
            rows.append(dict(mode=mode, image=Path(image['path']).name,
                             **metrics('before', before), **metrics('after', after),
                             paired_ratio=statistics.median(percentile(a, .5) / percentile(b, .5)
                                                            for a, b in zip(before, after))))
    return rows


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', required=True, type=Path)
    parser.add_argument('--after', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cpu', required=True, type=int)
    parser.add_argument('--order', choices=['uniform-first', 'control-first', 'control-only'],
                        default='uniform-first')
    args = parser.parse_args()
    args.before = args.before.resolve(strict=True)
    args.after = args.after.resolve(strict=True)
    if not all(p.is_file() and os.access(p, os.X_OK) for p in [args.before, args.after]):
        parser.error('Both benchmark paths must be executable files')
    if args.cpu not in os.sched_getaffinity(0):
        parser.error('CPU is outside the available affinity mask')
    return args


def main():
    args = arguments()
    os.sched_setaffinity(0, {args.cpu})
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    image_dir, raw_dir = output / 'input', output / 'raw'
    image_dir.mkdir()
    raw_dir.mkdir()
    images = generate(image_dir)
    if args.order == 'control-first':
        images = [images[-1], *images[:-1]]
    if args.order == 'control-only':
        images = images[-1:]
    (output / 'inputs.json').write_text(json.dumps(images, indent=2))
    receipts = {name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
                for name in ['before', 'after']}
    (output / 'receipt.json').write_text(json.dumps(dict(cpu=args.cpu, order=args.order,
                                                        executable_sha256=receipts), indent=2))
    result = summary(images, run(args, images, raw_dir))
    (output / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
