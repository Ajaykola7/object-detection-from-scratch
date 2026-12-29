import pathlib
import tempfile
import unittest

import numpy as np
import torch

from detect import boxes as B
from detect import data, metrics
from detect.model import STRIDE, Detector, detect, load, loss, save, to_tensor
from train import RUNS, fit, rate


def made_up(count=12, size=128, seed=0):
    """Plain pictures with one bright square each: something to build scenes from without any dataset."""
    rng = np.random.default_rng(seed)
    images = np.full((count, size, size, 3), 40, np.uint8)
    things = []
    for index in range(count):
        side = int(rng.integers(24, 64))
        x0, y0 = (int(v) for v in rng.integers(0, size - side, 2))
        images[index, y0:y0 + side, x0:x0 + side] = (220, 60, 60) if index % 2 else (60, 60, 220)
        things.append((np.array([index % 2]), np.array([[x0, y0, x0 + side, y0 + side]], np.float32)))
    return images, things


class Boxes(unittest.TestCase):
    def test_overlap_of_known_boxes(self):
        a = [[0, 0, 10, 10]]
        np.testing.assert_allclose(B.iou(a, [[0, 0, 10, 10], [5, 0, 15, 10], [10, 0, 20, 10], [2, 2, 4, 4]]), [[1, 1 / 3, 0, 0.04]])
        self.assertEqual(B.iou(a, np.zeros((0, 4))).shape, (1, 0))
        np.testing.assert_allclose(B.iou([[3, 3, 3, 9]], a), [[0]])                      # a box with no area overlaps nothing

    def test_overlap_against_counting_pixels(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            a, b = (np.sort(rng.integers(0, 40, (2, 2)), 0).T.reshape(-1)[[0, 2, 1, 3]] for _ in range(2))
            ys, xs = np.mgrid[0:40, 0:40]
            inside = [(xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1) for x0, y0, x1, y1 in (a, b)]
            union = (inside[0] | inside[1]).sum()
            self.assertAlmostEqual(B.iou([a], [b])[0, 0], (inside[0] & inside[1]).sum() / union if union else 0.0)

    def test_suppression_against_a_plain_loop(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            corner = rng.uniform(0, 60, (25, 2))
            boxes, scores = np.hstack([corner, corner + rng.uniform(5, 30, (25, 2))]), rng.random(25)
            kept = []
            for index in sorted(range(25), key=lambda i: -scores[i]):                  # the definition, one box at a time
                if all(B.iou(boxes[index:index + 1], boxes[k:k + 1])[0, 0] <= 0.4 for k in kept):
                    kept.append(index)
            self.assertEqual(list(B.nms(boxes, scores, 0.4)), kept)
        self.assertEqual(len(B.nms(np.zeros((0, 4)), np.zeros(0))), 0)

    def test_suppression_keeps_classes_apart(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10.0]])
        kept = B.suppress(boxes, np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1]), 0.5)
        np.testing.assert_array_equal(kept[2], [0, 1])                                  # the same place in another class stays
        np.testing.assert_allclose(kept[1], [0.9, 0.7])

    def test_decoding_undoes_the_targets(self):
        rng = np.random.default_rng(2)
        for _ in range(20):
            corner = rng.uniform(4, 60, (3, 2))
            truth = np.hstack([corner, corner + rng.uniform(12, 50, (3, 2))]).astype(np.float32)
            truth[:, [0, 2]] += np.array([0, 4, 8])[:, None]                             # keep the three centres in different cells
            labels = np.array([0, 1, 1])
            heat, wh, offset, mask = B.targets([(labels, truth)], 2, 128, STRIDE)
            self.assertEqual(mask.sum(), len(np.unique((truth[:, :2] + truth[:, 2:]) // (2 * STRIDE), axis=0)))
            boxes, scores, found = B.decode(heat[0], wh[0], offset[0], 128, STRIDE, floor=0.999)
            order = np.lexsort(boxes.T)
            np.testing.assert_allclose(boxes[order], truth[np.lexsort(truth.T)], atol=1e-3)
            np.testing.assert_array_equal(found[order], labels[np.lexsort(truth.T)])     # each box comes back with its own class
            self.assertTrue((scores == 1).all())

    def test_targets_peak_only_at_centres(self):
        heat, wh, offset, mask = B.targets([(np.array([1]), np.array([[20, 40, 60, 100]], np.float32))], 2, 128, STRIDE)
        self.assertEqual(heat[0, 0].max(), 0)                                           # nothing of the other class
        self.assertEqual((heat[0, 1] == 1).sum(), 1)
        self.assertEqual(np.unravel_index(heat[0, 1].argmax(), (32, 32)), (17, 10))     # row, column of the centre (40, 70) / 4
        np.testing.assert_allclose(wh[0, :, 17, 10], [40 / 128, 60 / 128])
        np.testing.assert_allclose(offset[0, :, 17, 10], [0, 0.5])

    def test_peaks_drop_the_neighbours_of_a_centre(self):
        heat = np.zeros((1, 8, 8), np.float32)
        heat[0, 3, 3], heat[0, 3, 4], heat[0, 6, 1] = 0.9, 0.8, 0.5
        flat = np.full((2, 8, 8), 0.1, np.float32)
        self.assertEqual(len(B.decode(heat, flat, flat, 32, 4)[0]), 2)
        self.assertEqual(len(B.decode(heat, flat, flat, 32, 4, peaks=False)[0]), 3)


class Scoring(unittest.TestCase):
    def test_average_precision_worked_by_hand(self):
        # five detections, most confident first: hit, miss, hit, miss, hit; three true boxes
        scores, hits = np.array([0.9, 0.8, 0.7, 0.6, 0.5]), np.array([True, False, True, False, True])
        recall, precision = metrics.curve(scores, hits, 3)
        np.testing.assert_allclose(recall, [1 / 3, 1 / 3, 2 / 3, 2 / 3, 1])
        np.testing.assert_allclose(precision, [1, 1 / 2, 2 / 3, 1 / 2, 3 / 5])
        self.assertAlmostEqual(metrics.average_precision(scores, hits, 3), (1 + 2 / 3 + 3 / 5) / 3)
        self.assertEqual(metrics.average_precision(scores, np.ones(5, bool), 5), 1.0)
        self.assertEqual(metrics.average_precision(np.zeros(0), np.zeros(0, bool), 4), 0.0)
        self.assertTrue(np.isnan(metrics.average_precision(scores, hits, 0)))

    def test_finding_one_thing_twice_is_one_hit_and_one_miss(self):
        truth = [np.array([[0, 0, 10, 10.0]])]
        twice = [(np.array([[0, 0, 10, 10.0], [1, 0, 11, 10.0]]), np.array([0.9, 0.8]))]
        scores, hits, total = metrics.match(twice, truth, 0.5)
        np.testing.assert_array_equal(hits, [True, False])
        self.assertEqual(total, 1)
        np.testing.assert_array_equal(metrics.match(twice, truth, 0.95)[1], [True, False])
        np.testing.assert_array_equal(metrics.match([(twice[0][0][::-1], twice[0][1])], truth, 0.95)[1], [False, True])

    def test_perfect_and_empty_detectors(self):
        images, things = made_up()
        perfect = [(boxes, np.ones(len(boxes)), labels) for labels, boxes in things]
        self.assertEqual(metrics.score(perfect, things, 2)["ap5095"], 1.0)
        nothing = [(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)) for _ in things]
        self.assertEqual(metrics.score(nothing, things, 2)["ap50"], 0.0)
        wrong_class = [(boxes, np.ones(len(boxes)), 1 - labels) for labels, boxes in things]
        self.assertEqual(metrics.score(wrong_class, things, 2)["ap50"], 0.0)
        np.testing.assert_allclose(metrics.best_overlap(perfect, things), 1.0)
        np.testing.assert_allclose(metrics.best_overlap(nothing, things), 0.0)

    def test_a_shifted_box_passes_loose_thresholds_only(self):
        truth = [(np.array([0]), np.array([[0, 0, 100, 100.0]]))]
        shifted = [(np.array([[10, 0, 110, 100.0]]), np.ones(1), np.array([0]))]         # overlap 90 / 110 = 0.818
        by_threshold = metrics.score(shifted, truth, 1)["by_class"][0]
        self.assertEqual([by_threshold[t] for t in (0.5, 0.8, 0.85, 0.95)], [1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(metrics.score(shifted, truth, 1)["ap5095"], 0.7)

    def test_confident_misses_cost_more_than_unsure_ones(self):
        truth = [(np.array([0]), np.array([[0, 0, 10, 10.0]]))]
        right, wrong = [0, 0, 10, 10.0], [50, 50, 60, 60.0]
        sure_miss = [(np.array([wrong, right]), np.array([0.9, 0.5]), np.zeros(2, int))]
        unsure_miss = [(np.array([wrong, right]), np.array([0.2, 0.5]), np.zeros(2, int))]
        self.assertEqual(metrics.score(sure_miss, truth, 1)["ap50"], 0.5)
        self.assertEqual(metrics.score(unsure_miss, truth, 1)["ap50"], 1.0)


class Scenes(unittest.TestCase):
    def test_annotation_file(self):
        text = ("<annotation><size><width>600</width><height>400</height></size><object><name>cat</name><bndbox><xmin>333</xmin>"
                "<ymin>72</ymin><xmax>425</xmax><ymax>158</ymax></bndbox></object><object><name>dog</name><bndbox><xmin>1</xmin>"
                "<ymin>2</ymin><xmax>3</xmax><ymax>4</ymax></bndbox></object></annotation>")
        self.assertEqual(data.parse(text), (600, 400, [(0, 333.0, 72.0, 425.0, 158.0), (1, 1.0, 2.0, 3.0, 4.0)]))

    def test_split_shares_no_photograph(self):
        train, validation, test = data.split(3686)
        self.assertEqual((len(train), len(validation), len(test)), (2800, 300, 586))
        self.assertEqual(len(set(train) | set(validation) | set(test)), 3686)
        np.testing.assert_array_equal(data.split(3686)[2], test)

    def test_mosaic_puts_each_box_on_its_own_square(self):
        images, things = made_up()
        canvas, labels, boxes = data.scene(images, things, [0, 1, 2, 3], [False, True, False, True])
        self.assertEqual((canvas.shape, len(labels)), ((128, 128, 3), 4))
        for place, (label, (x0, y0, x1, y1)) in enumerate(zip(labels, boxes)):
            row, col = divmod(place, 2)
            self.assertTrue(col * 64 <= x0 < x1 <= (col + 1) * 64 and row * 64 <= y0 < y1 <= (row + 1) * 64)
            inside = canvas[int(np.ceil(y0)) + 1:int(y1) - 1, int(np.ceil(x0)) + 1:int(x1) - 1]
            self.assertTrue((inside[..., 0 if label else 2] > 200).all())               # the bright square is where its box says

    def test_mirroring_moves_the_box_with_the_picture(self):
        images, things = made_up()
        image, boxes = data.tile(images[0], things[0][1], True)
        x0, y0, x1, y1 = boxes[0].astype(int)
        self.assertTrue((image[y0:y1, x0:x1, 2] > 200).all())
        self.assertEqual(image[y0:y1, x0:x1].size, (images[0][..., 2] > 200).sum() * 3)

    def test_jitter_keeps_each_box_on_its_object(self):
        images, things = made_up(count=30, seed=3)
        rng = np.random.default_rng(0)
        kept = 0
        for index in range(30):
            image, labels, boxes = data.jitter(images[index], *things[index], rng)
            self.assertEqual(image.shape, (128, 128, 3))
            for label, (x0, y0, x1, y1) in zip(labels, boxes):
                kept += 1
                self.assertTrue(0 <= x0 < x1 <= 128 and 0 <= y0 < y1 <= 128)
                inside = image[int(np.ceil(y0)) + 2:int(y1) - 2, int(np.ceil(x0)) + 2:int(x1) - 2].astype(int)
                channel = 0 if label else 2
                self.assertTrue((inside[..., channel] > inside[..., 1] + 40).all())        # still the coloured square, whatever the lighting
        self.assertGreater(kept, 15)
        self.assertGreater(len({data.jitter(images[0], *things[0], rng)[0].tobytes() for _ in range(5)}), 1)

    def test_batches_and_fixed_scenes(self):
        images, things = made_up()
        pictures, truths = data.batch(images, things, np.arange(12), 16, np.random.default_rng(0), mosaic=0.5)
        self.assertEqual(pictures.shape, (16, 128, 128, 3))
        self.assertEqual(sorted(set(len(t[0]) for t in truths)), [1, 4])
        self.assertEqual([len(t[0]) for t in data.batch(images, things, np.arange(12), 4, np.random.default_rng(0), mosaic=0.0)[1]], [1] * 4)
        first, second = (data.fixed_scenes(images, things, np.arange(12), 4, 5, seed=3) for _ in range(2))
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(len(data.fixed_scenes(images, things, np.arange(12), 1)[1]), 12)


class Network(unittest.TestCase):
    def test_output_maps(self):
        model = Detector(classes=2, width=8)
        logits, size, offset = model(torch.zeros(3, 3, 128, 128))
        self.assertEqual((logits.shape, size.shape, offset.shape), ((3, 2, 32, 32), (3, 2, 32, 32), (3, 2, 32, 32)))
        self.assertTrue(bool((size > 0).all() and (size < 1).all() and (offset > 0).all() and (offset < 1).all()))
        self.assertLess(torch.sigmoid(logits).max().item(), 0.5)                         # starts out saying "nothing here"
        fixed = Detector(classes=2, width=8, offsets=False)(torch.zeros(1, 3, 128, 128))[2]
        self.assertTrue(bool((fixed == 0.5).all()))

    def test_loss_is_lowest_at_the_right_answer(self):
        truths = [(np.array([0, 1]), np.array([[10, 10, 50, 60], [70, 64, 120, 120]], np.float32))]
        wanted = [torch.from_numpy(t) for t in B.targets(truths, 2, 128, STRIDE)]
        heat, wh, offset, _ = wanted
        logit = torch.logit(heat.clamp(1e-4, 1 - 1e-4))
        right = loss((logit, wh, offset), *wanted)[0].item()
        self.assertLess(right, 0.2)                                                      # not zero: the bells round a centre are soft targets
        self.assertGreater(loss((torch.roll(logit, 5, 3), wh, offset), *wanted)[0].item(), right + 1)     # the centres in the wrong place
        self.assertGreater(loss((logit, wh + 0.2, offset), *wanted)[0].item(), right + 0.5)              # the sizes wrong
        self.assertGreater(loss((logit, wh, offset * 0), *wanted)[0].item(), right + 0.1)

    def test_learns_to_find_squares(self):
        """A small detector trained for 150 steps on made-up squares finds them in mosaics it has not seen.
        (It ends near 0.9 where the limit is 0.5, on every thread count tried.)"""
        images, things = made_up(count=64, seed=1)
        torch.manual_seed(0)
        model = Detector(classes=2, width=8)
        fit(model, images, things, np.arange(48), steps=150, rows=16, peak=3e-3, device="cpu", rng=np.random.default_rng(0), every=1000)
        pictures, truths = data.fixed_scenes(images, things, np.arange(48, 64), 4, 12, seed=0)
        self.assertGreater(metrics.score(detect(model, pictures), truths, 2)["ap50"], 0.5)

    def test_saving(self):
        model = Detector(classes=2, width=8, offsets=False)
        x = to_tensor(made_up(2)[0])
        with tempfile.TemporaryDirectory() as folder:
            save(model, pathlib.Path(folder) / "m.pt", run="x")
            again, stored = load(pathlib.Path(folder) / "m.pt")
        self.assertEqual((stored["run"], again.offsets), ("x", False))
        model.eval()
        for a, b in zip(model(x), again(x)):
            torch.testing.assert_close(a, b)

    def test_schedule_and_runs(self):
        self.assertAlmostEqual(rate(0, 1000, 1.0), 0.01)
        self.assertAlmostEqual(rate(100, 1000, 1.0), 1.0)
        self.assertAlmostEqual(rate(999, 1000, 1.0), 0.05, places=3)
        self.assertTrue(all(rate(s, 1000, 1.0) >= rate(s + 1, 1000, 1.0) for s in range(100, 999)))
        self.assertEqual(set(RUNS), {"main", "no-jitter", "single-only", "no-offset", "quarter"})


if __name__ == "__main__":
    unittest.main()
