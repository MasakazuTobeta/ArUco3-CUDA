# SPDX-License-Identifier: Apache-2.0
"""Check the 96 px TriOrb Arc ID 511 fixture with one cell of white margin."""

from pathlib import Path
import sys


def check_marker(path):
    header = b"P5\n120 120\n255\n"
    data = Path(path).read_bytes()
    if not data.startswith(header) or len(data) != len(header) + 120 * 120:
        raise ValueError("expected a 120x120 binary PGM")
    pixels = data[len(header) :]

    def check(x, y, white):
        value = pixels[(y + 12) * 120 + x + 12]
        if value != (255 if white else 0):
            raise ValueError(f"marker pixel ({x}, {y}): expected white={white}, got {value}")

    payload = "001000010011011101000010011100101010"
    for index, bit in enumerate(payload):
        check(18 + index % 6 * 12, 18 + index // 6 * 12, bit == "1")
    for y in range(-12, 108):
        for x in range(-12, 108):
            if not (12 <= x < 84 and 12 <= y < 84):
                check(x, y, not (0 <= x < 96 and 0 <= y < 96))

    # The 4.68 px radius cuts three pixels off the convex corner's top
    # row and fills three at the corresponding concave corner.
    for offset in range(5):
        check(36 + offset, 12, offset >= 3)
        check(36 + offset, 35, offset < 3)

    # The alternating white and black cells at (36, 24) meet exactly.
    for y in range(21, 27):
        for x in range(33, 39):
            check(x, y, (x < 36) != (y < 24))


if __name__ == "__main__":
    check_marker(sys.argv[1])
