import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from welding.audio import AudioEncoder, audio_features, audio_segments, read_audio


class AudioTests(unittest.TestCase):
    def test_future_replacement_leaves_visible_features_and_tokens_unchanged(self):
        sr = 16000
        rng = np.random.default_rng(72)
        original = rng.uniform(-0.4, 0.4, (sr * 2, 2)).astype(np.float32)
        altered = original.copy()
        altered[20000:] = 0.95
        outputs = []
        encoder = AudioEncoder().eval()
        with tempfile.TemporaryDirectory() as folder:
            for index, pcm in enumerate((original, altered)):
                path = Path(folder) / f"{index}.flac"
                sf.write(path, pcm, sr, subtype="PCM_24")
                record = {"audio_path": path, "audio_start_s": 0.25, "audio_end_s": 2.0}
                wave, rate = read_audio(record, 1.0)
                self.assertEqual((wave.shape, rate), ((sr,), sr))
                np.testing.assert_allclose(
                    wave, pcm[4000:20000].mean(axis=1), atol=2e-7
                )
                mfcc = audio_features(wave, rate)
                segments, ends = audio_segments(wave, rate, {})
                self.assertEqual((mfcc.shape, segments.shape), ((40,), (3, 1, 64, 32)))
                self.assertLessEqual(float(ends.max()), 1.0)
                stream = (
                    torch.from_numpy(segments[None]),
                    torch.from_numpy(ends[None]),
                    torch.ones((1, 3), dtype=torch.bool),
                )
                with torch.no_grad():
                    tokens, _, _ = encoder(stream)
                self.assertEqual(tokens.shape, (1, 3, 128))
                outputs.append((mfcc, segments, ends, tokens.numpy()))
        for left, right in zip(*outputs):
            np.testing.assert_array_equal(left, right)

    def test_missing_alignment_short_wave_and_incomplete_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "short.flac"
            sf.write(path, np.zeros(100), 16000)
            wave, sr = read_audio({"audio_path": path}, None)
            self.assertEqual((wave.size, sr), (0, 16000))
            record = {
                "audio_path": path,
                "audio_start_s": 0,
                "audio_end_s": 100 / 16000,
            }
            wave, sr = read_audio(record, None)
            self.assertEqual(wave.size, 100)
            self.assertEqual(audio_features(wave, sr).shape, (0,))
            self.assertEqual(audio_segments(wave, sr, {})[0].shape, (0, 1, 64, 32))
            self.assertEqual(read_audio(record, 1.0)[0].size, 0)
            self.assertEqual(
                read_audio({"audio_path": path.with_suffix(".bad")}, None)[1], 0
            )

    def test_padding_and_empty_batch_stream(self):
        encoder = AudioEncoder()
        values = torch.randn((2, 2, 1, 64, 32))
        values[1].fill_(float("nan"))
        times = torch.tensor([[0.335, 0.0], [0.0, 0.0]])
        valid = torch.tensor([[True, False], [False, False]])
        tokens, returned_times, returned_valid = encoder((values, times, valid))
        self.assertIs(returned_times, times)
        self.assertIs(returned_valid, valid)
        self.assertTrue(torch.isfinite(tokens).all())
        self.assertEqual(torch.count_nonzero(tokens[~valid]).item(), 0)
        tokens[valid].square().mean().backward()
        self.assertGreater(encoder.encoder[0].weight.grad.abs().sum().item(), 0)
        self.assertEqual(
            encoder((values[:, :0], times[:, :0], valid[:, :0]))[0].shape, (2, 0, 128)
        )


if __name__ == "__main__":
    unittest.main()
