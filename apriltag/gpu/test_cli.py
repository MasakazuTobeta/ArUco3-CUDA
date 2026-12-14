# SPDX-License-Identifier: Apache-2.0
"""Check that a detector sequence produces usable CSV and reports output failures."""
import csv
import io
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    with tempfile.TemporaryDirectory() as scratch:
        first = Path(scratch) / 'double",comma.pgm'
        second = Path(scratch) / 'next\nlayout.pgm'
        for path, width in ((first, 17), (second, 21)):
            path.write_bytes(f"P5\n{width} 15\n255\n".encode() + bytes([255]) * width * 15)
        paths = [first, first, second, first]
        command = [
            sys.argv[1], "DICT_APRILTAG_36h11",
            "--video-reacquisition", "--video-full-search-interval", "2",
            "--video-max-pixel-delta", "0", *(str(path) for path in paths),
        ]
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode and any(message in run.stderr for message in
                                  ("no CUDA-capable device", "CUDA driver version is insufficient")):
            return 77
        if run.returncode:
            raise RuntimeError(run.stderr)
        if list(csv.reader(io.StringIO(run.stdout), strict=True)) != [
            ["image", str(path)] for path in paths
        ]:
            raise ValueError("image names did not round-trip through CSV")
        if Path("/dev/full").exists():
            with open("/dev/full", "wb") as sink:
                run = subprocess.run(command, stdout=sink, stderr=subprocess.PIPE, text=True)
            if run.returncode == 0 or "failed to write" not in run.stderr:
                raise ValueError("output failure was not reported")
        run = subprocess.run(
            command[:2] + ["--video-full-search-interval", "bad", str(first)],
            capture_output=True, text=True,
        )
        if run.returncode == 0 or "invalid number after --video-full-search-interval" not in run.stderr:
            raise ValueError("malformed interval was not reported")
        default_trace = subprocess.run(
            command[:2] + ["--trace-search", str(first), str(first)],
            capture_output=True, text=True, check=True,
        )
        if [
            row[1] for row in csv.reader(io.StringIO(default_trace.stdout))
            if row[0] == "search_path"
        ] != ["full", "full"]:
            raise ValueError("the default must search the full frame even when it repeats")
        traced = subprocess.run(
            command[:2] + [
                "--video-reacquisition", "--video-full-search-interval", "2",
                "--video-region-max-area-fraction", "0.1", "--video-region-padding", "64",
                "--video-motion-search-radius", "24",
                "--trace-search", str(first), str(first), str(first), str(second),
            ],
            capture_output=True, text=True,
            check=True,
        )
        if [
            row[1] for row in csv.reader(io.StringIO(traced.stdout)) if row[0] == "search_path"
        ] != ["full", "stationary", "full", "full"]:
            raise ValueError("search trace must report the stationary frame, refresh and layout change")
    return 0


if __name__ == "__main__":
    sys.exit(main())
