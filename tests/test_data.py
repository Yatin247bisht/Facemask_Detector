import tempfile
import unittest
import warnings
from pathlib import Path

from PIL import Image

from facemask.data import discover_samples, split_samples


class DatasetTests(unittest.TestCase):
    def make_dataset(self, root: Path, count: int = 20) -> None:
        for class_name, color in (("with_mask", "green"), ("without_mask", "red")):
            class_dir = root / class_name
            class_dir.mkdir(parents=True)
            for index in range(count):
                Image.new("RGB", (8, 8), color).save(class_dir / f"{index}.jpg")

    def test_discovers_labels_from_class_folders_and_skips_corrupt_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_dataset(root, count=3)
            (root / "with_mask" / "broken.jpg").write_bytes(b"not an image")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                samples = discover_samples(root)

            self.assertEqual(len(samples), 6)
            self.assertEqual(sum(sample.label == 1 for sample in samples), 3)
            self.assertEqual(sum(sample.label == 0 for sample in samples), 3)
            self.assertEqual(len(caught), 1)

    def test_splits_are_stratified_reproducible_and_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_dataset(root)
            samples = discover_samples(root)

            first = split_samples(samples, seed=7)
            second = split_samples(samples, seed=7)
            self.assertEqual(first, second)
            self.assertEqual(
                len(first.train) + len(first.validation) + len(first.test), len(samples)
            )
            paths = [sample.path for group in (first.train, first.validation, first.test) for sample in group]
            self.assertEqual(len(paths), len(set(paths)))
            for group in (first.train, first.validation, first.test):
                self.assertAlmostEqual(
                    sum(sample.label == 1 for sample in group) / len(group), 0.5, delta=0.1
                )

    def test_missing_dataset_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            discover_samples(Path("a-folder-that-does-not-exist"))


if __name__ == "__main__":
    unittest.main()
