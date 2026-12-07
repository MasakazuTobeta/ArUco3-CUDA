# SPDX-License-Identifier: Apache-2.0
"""Device-free tests; tiny generated protocol fixtures are not evaluation data."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import apriltag_augment as aug


class AugmentationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        data = b'P5\n2 2\n255\n\x00\x20\x80\xff'
        (self.root / 'source.pgm').write_bytes(data)
        self.original = data
        self.scene = {'name': 'first', 'path': 'source.pgm', 'sha256': aug.digest(data),
                      'markers': [{'id': 2, 'corners_px': [0, 0, 1, 0, 1, 1, 0, 1]}]}
        self.manifest = self.root / 'manifest.json'
        self.write_manifest([self.scene, {**self.scene, 'name': 'second'}])

    def write_manifest(self, scenes):
        self.manifest.write_text(json.dumps({'dictionary': 'DICT_APRILTAG_36h11',
                                             'scenes': scenes}))

    def test_reproducible_order_labels_and_sources(self):
        first = aug.derive(self.manifest, self.root / 'a')
        second = aug.derive(self.manifest, self.root / 'b')
        self.assertEqual(first, second)
        self.assertEqual([s['name'] for s in first['scenes']], ['first', 'second'])
        for scene in first['scenes']:
            self.assertEqual(scene['markers'], self.scene['markers'])
            data = (self.root / 'a' / scene['path']).read_bytes()
            self.assertEqual(data, (self.root / 'b' / scene['path']).read_bytes())
            self.assertEqual(aug.digest(data), scene['sha256'])
        self.assertEqual((self.root / 'source.pgm').read_bytes(), self.original)

    def test_gray_hash_tracks_derived_pixels(self):
        scene = {**self.scene, 'gray_sha256': aug.digest(aug.read_gray8(self.original)[2])}
        self.write_manifest([scene])
        result = aug.derive(self.manifest, self.root / 'derived')
        derived = result['scenes'][0]
        pixels = aug.read_gray8((self.root / 'derived' / derived['path']).read_bytes())[2]
        self.assertEqual(derived['gray_sha256'], aug.digest(pixels))
        self.assertNotEqual(derived['gray_sha256'], scene['gray_sha256'])
        aug.checked_frame(self.root / 'derived', derived)

    def test_rejects_stale_source_gray_hash(self):
        self.write_manifest([{**self.scene, 'gray_sha256': '0' * 64}])
        with self.assertRaisesRegex(ValueError, 'Gray8 checksum mismatch'):
            aug.derive(self.manifest, self.root / 'derived')
        self.assertFalse((self.root / 'derived').exists())

    def test_configurable_pixel_limit(self):
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                aug.derive(self.manifest, self.root / 'invalid', max_pixels=limit)
        with self.assertRaisesRegex(ValueError, 'dimensions outside limits'):
            aug.derive(self.manifest, self.root / 'small', max_pixels=3)
        self.assertFalse((self.root / 'small').exists())
        limited = aug.derive(self.manifest, self.root / 'limited', max_pixels=4)
        default = aug.derive(self.manifest, self.root / 'default')
        self.assertEqual(limited, default)

    def test_identity_and_seed_change(self):
        pixels = bytes(range(256))
        self.assertEqual(aug.augment_pixels(pixels, 0, 0, 0, 0), pixels)
        self.assertNotEqual(aug.augment_pixels(pixels, 1, 0, 20, 3),
                            aug.augment_pixels(pixels, 2, 0, 20, 3))

    def test_gray8_boundaries(self):
        self.assertEqual(aug.read_gray8(b'P5\r\n# x\n1 1\n255\n\n'), (1, 1, b'\n'))
        for data in (b'', b'P2\n1 1\n255\n0', b'P5\n0 1\n255\n',
                     b'P5\n1 1\n65535\n\0', b'P5\n1 1\n255\n',
                     b'P5\n1 1\n255\n\0\0', b'P5\n# incomplete'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                aug.read_gray8(data)

    def test_rejects_bad_parameters_and_existing_output(self):
        for options in ({'seed': -1}, {'seed': 2**64}, {'noise': 256}, {'exposure': -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                aug.derive(self.manifest, self.root / 'out', **options)
        with self.assertRaises(FileExistsError):
            aug.derive(self.manifest, self.root)

    def test_rejects_checksum_and_duplicate_names_before_writing(self):
        for scenes in ([{**self.scene, 'sha256': 'bad'}], [self.scene, self.scene]):
            self.write_manifest(scenes)
            with self.assertRaises(ValueError):
                aug.derive(self.manifest, self.root / 'out')
            self.assertFalse((self.root / 'out').exists())

    def test_rejects_invalid_labels_and_dimensions(self):
        cases = [{**self.scene, 'width': 3},
                 {**self.scene, 'markers': [{'id': 587, 'corners_px': [0] * 8}]},
                 {**self.scene, 'markers': [{'id': 2, 'corners_px': [float('nan')] * 8}]}]
        for scene in cases:
            self.write_manifest([scene])
            with self.subTest(scene=scene), self.assertRaises(ValueError):
                aug.derive(self.manifest, self.root / 'out')
            self.assertFalse((self.root / 'out').exists())

    def test_malformed_objects(self):
        for manifest in ([], None, {'dictionary': 'DICT_APRILTAG_36h11', 'scenes': [0]}):
            with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                aug.validate_manifest(manifest)
        for markers in ([None], [1], None):
            with self.subTest(markers=markers), self.assertRaises(ValueError):
                aug.validate_scene({**self.scene, 'markers': markers})

    def test_failure_cleans_staging_and_does_not_publish(self):
        with mock.patch.object(aug, 'augment_pixels', side_effect=OSError('injected failure')):
            with self.assertRaises(OSError):
                aug.derive(self.manifest, self.root / 'out')
        self.assertFalse((self.root / 'out').exists())
        self.assertEqual(list(self.root.glob('.out-*')), [])
        self.assertEqual((self.root / 'source.pgm').read_bytes(), self.original)

    def test_cr_separator_preserves_lf_first_pixel(self):
        self.assertEqual(aug.read_gray8(b'P5 1 1 255\r\n'), (1, 1, b'\n'))
        self.assertEqual(aug.read_gray8(b'P5 1 1 255\r\n\xff'), (1, 1, b'\xff'))

    def test_existing_benchmark_reader_accepts_output(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'apriltag' / 'benchmark'))
        import run_sequence
        aug.derive(self.manifest, self.root / 'derived')
        rows = [{'backend': 'project', 'scope': 'device', 'cycle': 0, 'frame': i,
                 'ms': 1.0, 'tags': []} for i in range(2)]
        argv = ['run_sequence', sys.executable, str(self.root / 'derived/manifest.json'),
                str(self.root / 'benchmark'), '--backend', 'project', '--decimate', '0',
                '--samples', '1']
        response = mock.Mock(stdout='\n'.join(json.dumps(row) for row in rows))
        with mock.patch.object(sys, 'argv', argv), mock.patch('subprocess.run', return_value=response):
            run_sequence.main()
        self.assertTrue((self.root / 'benchmark/observations.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
