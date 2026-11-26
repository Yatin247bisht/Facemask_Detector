import json
import tempfile
import unittest
from pathlib import Path

from facemask.data import CLASS_TO_LABEL
from facemask.metadata import load_metadata
from facemask.paths import model_artifact_paths


EXPECTED_CLASSES = {
    str(label): name
    for name, label in CLASS_TO_LABEL.items()
}


class MetadataTests(unittest.TestCase):
    def test_reads_model_preprocessing_and_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata.json"
            path.write_text(
                json.dumps(
                    {
                        "image_size": "128",
                        "threshold": 0.6,
                        "classes": EXPECTED_CLASSES,
                        "display_confidence_threshold": 0.8,
                    }
                ),
                encoding="utf-8",
            )

            metadata = load_metadata(path)

            self.assertEqual(metadata["image_size"], 128)
            self.assertEqual(metadata["threshold"], 0.6)
            self.assertEqual(metadata["classes"], {"0": "without_mask", "1": "with_mask"})
            self.assertEqual(metadata["display_confidence_threshold"], 0.8)

    def test_reports_malformed_and_invalid_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata.json"
            path.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Could not read"):
                load_metadata(path)

            path.write_text(
                json.dumps({"image_size": 0, "classes": EXPECTED_CLASSES}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "greater than zero"):
                load_metadata(path)

    def test_rejects_reversed_legacy_class_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata.json"
            path.write_text(
                json.dumps(
                    {
                        "image_size": 128,
                        "classes": {"0": "with_mask", "1": "without_mask"},
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "incompatible class mapping"):
                load_metadata(path)

    def test_reports_missing_metadata(self) -> None:
        with self.assertRaisesRegex(ValueError, "metadata is missing"):
            load_metadata(Path("missing-metadata.json"))

    def test_artifact_paths_can_target_a_railway_volume(self) -> None:
        model, metadata = model_artifact_paths(
            "/app",
            {
                "FACEMASK_MODEL_PATH": "/app/artifacts/models/face_mask_detector.keras",
            },
        )

        self.assertEqual(model, Path("/app/artifacts/models/face_mask_detector.keras"))
        self.assertEqual(metadata, Path("/app/artifacts/models/metadata.json"))


if __name__ == "__main__":
    unittest.main()
