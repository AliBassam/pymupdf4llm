"""
Tests for RapidOCR_DetOnly compatibility with rapidocr_onnxruntime >= 1.3.0.

rapidocr_onnxruntime 1.3.0 renamed the text_detector attribute to text_det.
RapidOCR_DetOnly.__call__ must handle both names so that users upgrading
the OCR package don't get a silent RuntimeError.
"""

import unittest.mock as mock

import numpy as np
import pytest


def _rapidocr_available():
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _rapidocr_available(), reason="rapidocr_onnxruntime not installed")
class TestRapidOCRDetOnlyAPICompat:
    """Verify RapidOCR_DetOnly works across rapidocr_onnxruntime API versions."""

    @pytest.fixture
    def img(self):
        return np.zeros((100, 100, 3), dtype=np.uint8)

    @pytest.fixture
    def fake_result(self):
        boxes = [[[0, 0], [10, 0], [10, 10], [0, 10]]]
        scores = [0.9]
        return boxes, scores

    def _bare_instance(self, api_cls):
        """Return a RapidOCR_DetOnly instance without calling __init__ (avoids loading models)."""
        return api_cls.__new__(api_cls)

    def test_new_api_text_det(self, img, fake_result):
        """Uses text_det (rapidocr_onnxruntime >= 1.3.0) when text_detector is absent."""
        from pymupdf4llm.ocr.rapidtess_api import RapidOCR_DetOnly

        boxes, scores = fake_result
        fake_det = mock.Mock(return_value=(boxes, scores))

        det = self._bare_instance(RapidOCR_DetOnly)
        det.text_det = fake_det  # new attribute name

        result_boxes, result_scores = det(img)
        assert result_boxes == boxes
        assert result_scores == scores
        fake_det.assert_called_once_with(img)

    def test_old_api_text_detector(self, img, fake_result):
        """Falls back to text_detector (rapidocr_onnxruntime < 1.3.0) when text_det is absent."""
        from pymupdf4llm.ocr.rapidtess_api import RapidOCR_DetOnly

        boxes, scores = fake_result
        fake_det = mock.Mock(return_value=(boxes, scores))

        det = self._bare_instance(RapidOCR_DetOnly)
        det.text_detector = fake_det  # old attribute name

        result_boxes, result_scores = det(img)
        assert result_boxes == boxes
        assert result_scores == scores
        fake_det.assert_called_once_with(img)

    def test_new_api_takes_priority(self, img, fake_result):
        """text_det is preferred over text_detector when both are present."""
        from pymupdf4llm.ocr.rapidtess_api import RapidOCR_DetOnly

        boxes, scores = fake_result
        new_det = mock.Mock(return_value=(boxes, scores))
        old_det = mock.Mock(return_value=([[[99, 99]]], [0.1]))

        det = self._bare_instance(RapidOCR_DetOnly)
        det.text_det = new_det
        det.text_detector = old_det

        det(img)
        new_det.assert_called_once_with(img)
        old_det.assert_not_called()

    def test_neither_raises(self, img):
        """RuntimeError is raised when neither text_det nor text_detector exists."""
        from pymupdf4llm.ocr.rapidtess_api import RapidOCR_DetOnly

        det = self._bare_instance(RapidOCR_DetOnly)
        with pytest.raises(RuntimeError, match="No text detector available"):
            det(img)


@pytest.mark.skipif(not _rapidocr_available(), reason="rapidocr_onnxruntime not installed")
class TestPaddleTessDetOnlyAPICompat:
    """Same API compatibility checks for paddletess_api.RapidOCR_DetOnly."""

    @pytest.fixture
    def img(self):
        return np.zeros((100, 100, 3), dtype=np.uint8)

    @pytest.fixture
    def fake_result(self):
        boxes = [[[0, 0], [10, 0], [10, 10], [0, 10]]]
        scores = [0.9]
        return boxes, scores

    def _bare_instance(self, api_cls):
        return api_cls.__new__(api_cls)

    def test_new_api_text_det(self, img, fake_result):
        """Uses text_det (>= 1.3.0) in paddletess_api as well."""
        from pymupdf4llm.ocr.paddletess_api import RapidOCR_DetOnly

        boxes, scores = fake_result
        fake_det = mock.Mock(return_value=(boxes, scores))

        det = self._bare_instance(RapidOCR_DetOnly)
        det.text_det = fake_det

        result_boxes, result_scores = det(img)
        assert result_boxes == boxes
        assert result_scores == scores

    def test_old_api_text_detector(self, img, fake_result):
        """Falls back to text_detector (< 1.3.0) in paddletess_api."""
        from pymupdf4llm.ocr.paddletess_api import RapidOCR_DetOnly

        boxes, scores = fake_result
        fake_det = mock.Mock(return_value=(boxes, scores))

        det = self._bare_instance(RapidOCR_DetOnly)
        det.text_detector = fake_det

        result_boxes, result_scores = det(img)
        assert result_boxes == boxes
        assert result_scores == scores

    def test_neither_raises(self, img):
        """RuntimeError is raised when no detector attribute exists."""
        from pymupdf4llm.ocr.paddletess_api import RapidOCR_DetOnly

        det = self._bare_instance(RapidOCR_DetOnly)
        with pytest.raises(RuntimeError, match="No text detector available"):
            det(img)
