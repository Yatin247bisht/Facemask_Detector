import unittest

from facemask.model import validate_classifier_contract


class Rescaling:
    def __init__(self, scale):
        self.scale = scale

    def get_config(self):
        return {"scale": self.scale}


class FakeModel:
    input_shape = (None, 128, 128, 3)
    output_shape = (None, 1)

    def __init__(self, *, input_shape=None, output_shape=None, scale=1 / 255):
        if input_shape is not None:
            self.input_shape = input_shape
        if output_shape is not None:
            self.output_shape = output_shape
        self.layers = [Rescaling(scale)]


class ModelContractTests(unittest.TestCase):
    def test_accepts_expected_sigmoid_image_model_contract(self) -> None:
        validate_classifier_contract(FakeModel(), image_size=128)

    def test_rejects_legacy_two_output_model(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Legacy two-output"):
            validate_classifier_contract(FakeModel(output_shape=(None, 2)))

    def test_rejects_model_with_different_image_size(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "matching model and metadata"):
            validate_classifier_contract(FakeModel(), image_size=64)

    def test_rejects_model_with_incompatible_preprocessing(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Rescaling"):
            validate_classifier_contract(FakeModel(scale=1.0))


if __name__ == "__main__":
    unittest.main()
