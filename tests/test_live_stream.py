import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("miniaudio"), "requires macOS stream dependencies")
class StreamTests(unittest.TestCase):
    def test_ffmpeg_stereo_input(self):
        from io import BytesIO
        from uvr6.live_stream import decode_pcm
        samples = np.arange(44110, dtype="<f4").reshape(-1, 2)
        blocks = list(decode_pcm(BytesIO(samples.tobytes())))
        self.assertEqual([block.shape for block in blocks], [(2, 22050), (2, 5)])
        np.testing.assert_array_equal(np.concatenate(blocks, axis=1), samples.T)
        with self.assertRaises(ValueError):
            list(decode_pcm(BytesIO(b"short")))

    def test_overlap_preserves_frames(self):
        from uvr6.live_stream import separate_blocks
        for length in (0, 1, 7, 8, 9, 14, 15, 97):
            with self.subTest(length=length):
                audio = np.arange(2 * length, dtype=np.float32).reshape(2, length)
                chunks = np.split(audio, [1, 4, 6], axis=1)
                blocks = list(separate_blocks(chunks, lambda x: x[None].copy(), window=8, fade=2))
                if length:
                    np.testing.assert_array_equal(np.concatenate(blocks, axis=-1)[0], audio)
                else:
                    self.assertFalse(blocks)

    def test_crossfade(self):
        from uvr6.live_stream import separate_blocks
        numbers = iter((1, 2))
        def predict(audio):
            return np.full((6, 2, 8), next(numbers), dtype=np.float32)
        blocks = separate_blocks([np.zeros((2, 13))], predict, window=8, fade=3)
        samples = np.concatenate(list(blocks), axis=-1)
        np.testing.assert_array_equal(samples[0, 0], [1]*6 + [1.5] + [2]*6)

    def test_stream_addresses(self):
        from uvr6.live_stream import validate_url
        for address in ("file:///music", "http://example.org/song", "https://name:pass@example.org", "ftp://localhost"):
            with self.assertRaises(ValueError):
                validate_url(address)
        for address in ("https://example.org/radio", "http://127.0.0.1:8080/music"):
            self.assertEqual(validate_url(address), address)
