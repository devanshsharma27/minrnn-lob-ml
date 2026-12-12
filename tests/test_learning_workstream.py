import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from learning.data import prepare
from learning.evaluate import fit_offsets, offset_predict
from learning.models import HORIZONS, Forecast, Hierarchy, pinball
from learning.train import entropy_weights
from minrnn.protocols import load_day_segments


class LearningWorkstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_f3_control_matches_architecture(self):
        self.assertEqual(sum(p.numel() for p in Hierarchy("HD0").parameters()), 54531)
        multi = Forecast(4, auxiliary=4)
        multi.eval()
        self.assertEqual(set(multi(torch.zeros(2, 10, 54))), {"logits"})
        self.assertEqual(multi.deployment_parameters(), 55116)

    def test_hierarchy_and_pinball(self):
        for tag in ("HD1", "HD4", "HD5", "HD6"):
            model = Hierarchy(tag)
            raw = model(torch.randn(3, 10, 54))
            lp = model.log_prob(raw)
            torch.testing.assert_close(lp.exp().sum(1), torch.ones(3))
            self.assertTrue(torch.isfinite(model.loss(raw, torch.tensor([0, 1, 2]))))
        q = torch.tensor([[[0., 0., 0.]]])
        torch.testing.assert_close(pinball(q, torch.ones(1, 1)), torch.tensor(.5))

    def test_inverse_entropy_weights_are_positive_and_normalized(self):
        labels = torch.tensor([[1, 0], [1, 1], [1, 2], [0, 1]])
        weights = entropy_weights(labels)
        self.assertGreater(weights[0], weights[1])
        self.assertTrue((weights > 0).all())
        torch.testing.assert_close(weights.mean(), torch.ones(()))

    def test_cross_fitted_search_uses_correct_ties(self):
        lp = np.array([[0., 0., 0.], [-1., 0., 0.], [-1., -1., 0.]])
        y = np.array([0, 1, 2])
        offsets = fit_offsets(lp, y, np.array([0.]))
        np.testing.assert_array_equal(offset_predict(lp, offsets), y)

    @unittest.skipUnless(Path("data/fi2010/Train_Dst_NoAuction_DecPre_CF_7.npy").is_file(),
                         "FI-2010 arrays absent")
    def test_common_endpoints_and_actual_forward_return(self):
        args = SimpleNamespace(segments=Path("data_official/day_segments.json"),
                               data=Path("data/fi2010"), val_day=7, historical=False)
        tr, val, test, norm = prepare(args, HORIZONS, max(HORIZONS))
        self.assertIsNone(test)
        self.assertEqual((len(tr.index), len(val.index), norm["purge_rows"]), (211434, 36351, 100))
        self.assertEqual(val.y[val.index].shape, (36351, 4))
        first = load_day_segments(args.segments)[0]
        raw = np.load(args.data / first["file"], mmap_mode="r")
        offset = first["start"] + 99
        mid = .5 * (raw[0, offset:offset + 11].astype(float)
                    + raw[2, offset:offset + 11].astype(float))
        expected = [1e4 * (mid[1:k + 1].mean() / mid[0] - 1) for k in (1, 2, 5, 10)]
        np.testing.assert_allclose(tr.returns[tr.index[0]].numpy(), expected, atol=1e-5)
        segments = sorted((s for s in load_day_segments(args.segments) if s["day"] <= 6),
                          key=lambda s: (s["day"], s["file"], s["start"]))
        offset = 0
        ends = tr.index.numpy() + 99
        for s in segments:
            size = s["end"] - s["start"]
            inside = ends[(ends >= offset) & (ends < offset + size)]
            self.assertEqual(inside[0], offset + 99)
            self.assertEqual(inside[-1], offset + size - 101)
            offset += size


if __name__ == "__main__":
    unittest.main()
