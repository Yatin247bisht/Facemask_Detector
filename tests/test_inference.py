import unittest

import numpy as np
from PIL import Image

from facemask.data import CLASS_TO_LABEL, LABEL_TO_CLASS
from facemask.predict import interpret_probability, predict_probability


class FakeModel:
    def __init__(self, value: float) -> None:
        self.value = value
        self.input_shape = None
        self.output_shape = (None, 1)

    def predict(self, batch, verbose=0):
        self.input_shape = batch.shape
        return np.array([[self.value]], dtype=np.float32)


class InferenceTests(unittest.TestCase):
    def test_binary_class_mapping_is_explicit(self) -> None:
        self.assertEqual(CLASS_TO_LABEL, {"without_mask": 0, "with_mask": 1})
        self.assertEqual(LABEL_TO_CLASS, {0: "without_mask", 1: "with_mask"})

    def test_borderline_with_mask_score_is_reported_as_uncertain(self) -> None:
        label, score, uncertain = interpret_probability(0.65)

        self.assertEqual(label, CLASS_TO_LABEL["with_mask"])
        self.assertAlmostEqual(score, 0.65)
        self.assertTrue(uncertain)

    def test_borderline_without_mask_score_uses_same_uncertainty_rule(self) -> None:
        label, score, uncertain = interpret_probability(0.35)

        self.assertEqual(label, CLASS_TO_LABEL["without_mask"])
        self.assertAlmostEqual(score, 0.65)
        self.assertTrue(uncertain)

    def test_high_score_is_a_suggestion_but_not_marked_low_confidence(self) -> None:
        label, score, uncertain = interpret_probability(0.9)

        self.assertEqual(label, CLASS_TO_LABEL["with_mask"])
        self.assertAlmostEqual(score, 0.9)
        self.assertFalse(uncertain)

    def test_exact_display_threshold_is_not_marked_low_confidence(self) -> None:
        _, score, uncertain = interpret_probability(0.8)

        self.assertEqual(score, 0.8)
        self.assertFalse(uncertain)

    def test_preprocesses_a_face_crop_and_returns_mask_probability(self) -> None:
        model = FakeModel(0.82)
        probability = predict_probability(model, Image.new("L", (20, 10), 128), 32)

        self.assertAlmostEqual(probability, 0.82, places=5)
        self.assertEqual(model.input_shape, (1, 32, 32, 3))

    def test_rejects_invalid_model_output(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside"):
            predict_probability(FakeModel(1.2), Image.new("RGB", (8, 8)), 16)

    def test_rejects_legacy_two_output_model(self) -> None:
        model = FakeModel(0.65)
        model.output_shape = (None, 2)

        with self.assertRaisesRegex(ValueError, "single-sigmoid"):
            predict_probability(model, Image.new("RGB", (8, 8)), 16)


if __name__ == "__main__":
    unittest.main()
