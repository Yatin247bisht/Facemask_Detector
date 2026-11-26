import unittest

import numpy as np

from facemask.live import annotate_frame


class FakeDetector:
    def __init__(self, faces=None):
        self.faces = faces or [(1, 1, 4, 4)]

    def detectMultiScale(self, image, scaleFactor, minNeighbors):
        return self.faces


class FakeCv2:
    COLOR_BGR2GRAY = 1
    COLOR_BGR2RGB = 2
    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self):
        self.labels = []

    def cvtColor(self, image, conversion):
        if conversion == self.COLOR_BGR2GRAY:
            return image[:, :, 0]
        return image[:, :, ::-1]

    def rectangle(self, image, first, second, color, thickness):
        return None

    def putText(self, image, text, *args):
        self.labels.append(text)


class FakeModel:
    output_shape = (None, 1)

    def __init__(self, value=0.9):
        self.value = value

    def predict(self, batch, verbose=0):
        return np.array([[self.value]], dtype=np.float32)


class LiveDetectionTests(unittest.TestCase):
    def test_draws_face_box_without_classifier_weights(self) -> None:
        cv2 = FakeCv2()
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        result, face_count = annotate_frame(frame, FakeDetector(), cv2)

        self.assertIs(result, frame)
        self.assertEqual(face_count, 1)
        self.assertEqual(
            cv2.labels,
            ["Faces detected: 1", "Face 1 [x=1, y=1]: detected"],
        )

    def test_classifies_detected_face_only_when_model_is_available(self) -> None:
        cv2 = FakeCv2()
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        _, face_count = annotate_frame(
            frame, FakeDetector(), cv2, model=FakeModel(), image_size=16
        )

        self.assertEqual(face_count, 1)
        self.assertEqual(
            cv2.labels,
            ["Faces detected: 1", "Face 1 [x=1, y=1]: with mask (90%)"],
        )

    def test_live_camera_shows_borderline_score_as_uncertain(self) -> None:
        cv2 = FakeCv2()
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        _, face_count = annotate_frame(
            frame, FakeDetector(), cv2, model=FakeModel(value=0.65), image_size=16
        )

        self.assertEqual(face_count, 1)
        self.assertEqual(
            cv2.labels,
            [
                "Faces detected: 1",
                "Face 1 [x=1, y=1]: uncertain, leans with mask (65%)",
            ],
        )

    def test_labels_each_face_anonymously_without_identity_tracking(self) -> None:
        cv2 = FakeCv2()
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        detector = FakeDetector([(0, 0, 2, 2), (4, 4, 2, 2)])

        _, face_count = annotate_frame(
            frame, detector, cv2, model=FakeModel(value=0.1), image_size=16
        )

        self.assertEqual(face_count, 2)
        self.assertEqual(
            cv2.labels,
            [
                "Faces detected: 2",
                "Face 1 [x=0, y=0]: without mask (90%)",
                "Face 2 [x=4, y=4]: without mask (90%)",
            ],
        )


if __name__ == "__main__":
    unittest.main()
