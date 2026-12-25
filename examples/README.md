# Samples

| Program | Needs a GPU | What it does |
| --- | --- | --- |
| `generate_marker` | No | Render a built-in dictionary entry as an 8-bit grayscale PGM. |
| `detect_image` | Yes | Upload a PGM, detect on a stream and print IDs, rotations and corners. |

Both programs are available in C++ and Python with the same command-line options.
The Python binding uses the standard library. Neither language requires OpenCV.

## Build

Follow the [quick start](../README.md#detect-your-first-marker) to build the samples
in `build/native/examples/`. Top-level builds include them by default.
Set `ARUCO3CUDA_BUILD_EXAMPLES=OFF` to omit them.

### Building against an installed package

From the repository root after the quick start, install the library into a local
prefix and build the standalone samples against it.

```bash
cmake --install build/native --prefix "$PWD/build/prefix"
cmake -S examples -B build/examples -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/examples
```

In a C++ application, use the exported targets. The consumer only needs to enable
the CXX language in CMake.

```cmake
find_package(aruco3cuda REQUIRED)
target_link_libraries(your_target PRIVATE aruco3cuda::core aruco3cuda::dictionary)
```

## Run, in C++

```bash
cd build/native/examples
./generate_marker --id 42 --size 200 --margin 40 --output marker.pgm
./detect_image --input marker.pgm
```

```
wrote marker.pgm: 280x280, DICT_ARUCO_MIP_36h12 id=42, marker 200 px, margin 40 px
aruco3cuda   : 0.1.0
input        : marker.pgm (280x280)
dictionary   : DICT_ARUCO_MIP_36h12 (6x6 bits, 250 ids)
configuration: ArUco3 on, corner refinement kSubpix, explicit stream, 1 iteration(s)
detectable   : markers of side 46.0 px or more in this image
workspace    : 1 allocation(s), 0 reallocation(s), peak 7.54 MiB
detections   : 1 (accepted 1)
  [0] id=42 rotation=2 corners= (39.59, 39.59) (239.41, 39.59) (239.42, 239.42) (39.59, 239.41)
```

The marker was drawn with its outer edge at 40 and 239, and the refined corners land
within 0.5 px of that. `rotation=2` is not an error: it records the rotation the
dictionary match had to undo, and the corners in `corners_` have already had it
applied. `--repeat 8` shows that the allocation count stays at 1 no matter how many
frames go through.

### TriOrb Arc

Use the same `--dictionary` for rendering and detection. The marker size includes
the one-cell black border. Add one white cell of margin on each side.

| Family | Dictionary | ID range | Total cells per side |
| --- | --- | --- | --- |
| TriOrb_Arc_5x5 | `DICT_TRIORB_ARC_5X5` | 0–255 | 7 |
| TriOrb_Arc_6x6 | `DICT_TRIORB_ARC_6X6` | 0–511 | 8 |
| TriOrb_Arc_7x7 | `DICT_TRIORB_ARC_7X7` | 0–2047 | 9 |

```bash
./generate_marker --dictionary DICT_TRIORB_ARC_6X6 --id 511 --size 96 --margin 12 --output arc.pgm
./detect_image --dictionary DICT_TRIORB_ARC_6X6 --input arc.pgm
```

## Run, in Python

The Python samples are the same two programs against the same library, through
the C ABI and `ctypes`. Nothing is compiled for them, so they run against the
build tree directly.

```bash
export PYTHONPATH=build/native/python:examples/python
python3 examples/python/generate_marker.py --id 42 --size 200 --margin 40 --output marker.pgm
python3 examples/python/detect_image.py --input marker.pgm
```

The output is the same, line for line, and `generate_marker.py` writes the same
bytes as its C++ counterpart. Reading the two side by side is the point: the same
sequence of calls, in two languages.

Using the library directly is shorter than the sample, because the sample also
parses arguments and reads a file.

```python
import aruco3cuda

config = aruco3cuda.Config(max_width_px=280, max_height_px=280)
with aruco3cuda.Detector() as detector:
    detector.initialize("DICT_ARUCO_MIP_36h12", config)
    with aruco3cuda.DeviceImage.from_host(pixels, 280, 280) as image:
        with aruco3cuda.Stream() as stream:
            detector.detect(image, stream)
            for detection in detector.download(stream):
                print(detection.id, detection.corners)
```

`detect()` takes device-resident input: a `DeviceImage`, or anything exposing
`__cuda_array_interface__`, which is how a CuPy or PyTorch array is handed over
without a copy. A host buffer is rejected with a message naming
`DeviceImage.from_host`, so that the transfer is visible where it happens rather
than hidden inside every frame. The design is written up in
[C ABI and Python binding](../docs/design/c-abi-and-python.md).

## If nothing is detected

Almost always the marker is too small for the ArUco3 strategy. It segments a
downscaled image, so a marker below

    min_side_length_canonical_img_px_ + max(width, height) * min_marker_length_ratio_original_img_

pixels on a side cannot be found at all. `detect_image` prints that bound on the
`detectable` line, and `--no-aruco3` removes it at the cost of segmenting the image at
full resolution. Two of the automated tests pin this down from both sides: the same
40 px marker in an 840x840 image is missed with ArUco3 on and found with it off.

The second most common cause is a missing quiet zone. A marker whose black border
touches the edge of the image is rejected by `min_distance_to_border_px_`, which is
why `generate_marker` has a `--margin` option and why it defaults to a non-zero
value.

## Notes on the code

`pgm.hpp`, `pgm.cpp`, and `python/pgm.py` are the samples' own scaffolding, not
part of the library.
Binary PGM (P5) was chosen because it stores exactly what the detector takes, 8-bit
grayscale, so no conversion step hides between the file and the API being shown. The
parser rejects ASCII PGM (P2) and 16-bit PGM by name rather than misreading them.

Every option is validated before it reaches the library, in keeping with the rule in
[CONTRIBUTING.md](../CONTRIBUTING.md) that external input is not trusted. The
automated tests cover the nominal, error, and boundary cases of all four
programs, including the generate-then-detect round trip in each language:
[C++](../test/cli/CMakeLists.txt) and [Python](../test/python/CMakeLists.txt).

The samples are excluded from the coverage filter in
`cmake/Aruco3CudaOptions.cmake`. They are demonstration code, and measuring them
would report a number about the samples rather than about the library. The
Python files are not measured at all, which is recorded as an open question in
[C ABI and Python binding](../docs/design/c-abi-and-python.md).

### Provenance of the rendering rule

TriOrb Arc follows the geometry of the
[Instanttagmonitor print design](https://github.com/MasakazuTobeta/Instanttagmonitor/blob/a59dd5abbae34ee19acf992f30c87ef33d6999c8/src/app/lib/triOrbArc.js).
Both generators sample circular arcs of radius 0.39 cell at pixel centers,
keeping diagonal checkerboard junctions sharp. The [C++ sampler](../include/aruco3cuda/triorb_render.hpp)
and its Python counterpart use an independent geometric calculation.

For OpenCV dictionaries, both `generate_marker` programs reproduce the rule that
`cv::aruco::Dictionary::generateImageMarker` uses in OpenCV 4.x (Apache-2.0):
the border cells are black, an inner bit of 1 is
white and 0 is black, and the cell grid is scaled up by nearest neighbour. Only the
observable rule is reproduced; no OpenCV code is copied, and nothing here derives
from the GPLv3 ArUco distribution. The output was checked against
`generateImageMarker` for ids 0, 7, 13, 42, and 249 at sides of 8, 61, 96, 100, 200,
203, and 240 pixels, with 1 and 2 border bits, and is identical byte for byte in
every case. Three of those combinations are kept as tests that compare the C++
and Python renderers to each other on every run. See [Intellectual property and licensing](../docs/ip-and-licensing.md).
