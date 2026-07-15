"""
vision_models.py

TensorRT-backed model adapters for Zero's vision stack.

Contains:
- RetinaFaceTRT: face detector
- ArcFaceTRT: face embedding model

This module should NOT contain:
- websocket/http clients
- track matching policy
- known-face database logic
- event emission
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .face_types import FaceDetection, FaceTrack, l2_normalize


class RetinaFaceTRT:
    def __init__(
        self,
        *,
        engine_path: str,
        input_name: str,
        input_width: int = 640,
        input_height: int = 640,
        confidence_threshold: float = 0.7,
        nms_threshold: float = 0.4,
    ):
        from ..utils.trt_wrapper import TRTModel  # adjust import if packaged differently

        self.model = TRTModel(engine_path)
        self.input_name = input_name
        self.input_width = input_width
        self.input_height = input_height
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.priors = self._generate_priors()
        self._resized_u8 = np.empty(
            (self.input_height, self.input_width, 3), dtype=np.uint8
        )
        self._float_hwc = np.empty(
            (self.input_height, self.input_width, 3), dtype=np.float32
        )
        self._mean_bgr = np.array([104.0, 117.0, 123.0], dtype=np.float32)

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        input_tensor, meta = self._preprocess(frame_bgr)
        outputs = self.model.infer(self.input_name, input_tensor)
        return self._postprocess_retinaface(outputs, meta)

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        original_h, original_w = frame_bgr.shape[:2]
        cv2.resize(
            frame_bgr,
            (self.input_width, self.input_height),
            dst=self._resized_u8,
        )
        np.subtract(
            self._resized_u8,
            self._mean_bgr,
            out=self._float_hwc,
            casting="unsafe",
        )
        shape = (1, 3, self.input_height, self.input_width)
        if hasattr(self.model, "input_array"):
            img = self.model.input_array(self.input_name, shape)
        else:
            img = np.empty(shape, dtype=np.float32)
        np.copyto(img[0], self._float_hwc.transpose(2, 0, 1), casting="unsafe")

        return img, {
            "original_w": original_w,
            "original_h": original_h,
            "input_w": self.input_width,
            "input_h": self.input_height,
        }

    def _generate_priors(self) -> np.ndarray:
        min_sizes = [[16, 32], [64, 128], [256, 512]]
        steps = [8, 16, 32]

        priors = []

        for min_sizes_for_level, step in zip(min_sizes, steps):
            feature_h = int(math.ceil(self.input_height / step))
            feature_w = int(math.ceil(self.input_width / step))

            for i in range(feature_h):
                for j in range(feature_w):
                    for min_size in min_sizes_for_level:
                        cx = (j + 0.5) * step / self.input_width
                        cy = (i + 0.5) * step / self.input_height
                        s_kx = min_size / self.input_width
                        s_ky = min_size / self.input_height
                        priors.append([cx, cy, s_kx, s_ky])

        return np.asarray(priors, dtype=np.float32)

    def _postprocess_retinaface(
        self,
        outputs: dict[str, np.ndarray],
        meta: dict[str, Any],
    ) -> list[FaceDetection]:
        variance = [0.1, 0.2]

        loc = np.squeeze(outputs["loc"], axis=0)
        conf = np.squeeze(outputs["conf"], axis=0)
        landmarks_raw = np.squeeze(outputs["landmarks"], axis=0)

        if self.priors.shape[0] != loc.shape[0]:
            raise ValueError(
                f"Prior count mismatch: priors={self.priors.shape[0]} loc={loc.shape[0]}"
            )

        scores = conf[:, 1]
        keep = scores >= self.confidence_threshold
        if not np.any(keep):
            return []

        # Decode only viable candidates. RetinaFace commonly produces thousands
        # of priors, while few survive the confidence threshold.
        priors = self.priors[keep]
        loc = loc[keep]
        landmarks_raw = landmarks_raw[keep]
        scores = scores[keep]

        boxes = np.empty_like(loc, dtype=np.float32)
        boxes[:, :2] = priors[:, :2] + loc[:, :2] * variance[0] * priors[:, 2:]
        boxes[:, 2:] = priors[:, 2:] * np.exp(loc[:, 2:] * variance[1])

        boxes_xyxy = np.empty_like(boxes, dtype=np.float32)
        boxes_xyxy[:, :2] = boxes[:, :2] - boxes[:, 2:] / 2
        boxes_xyxy[:, 2:] = boxes[:, :2] + boxes[:, 2:] / 2
        boxes_xyxy = np.clip(boxes_xyxy, 0.0, 1.0)

        landmarks = np.empty_like(landmarks_raw, dtype=np.float32)
        landmarks[:, 0::2] = (
            priors[:, 0:1]
            + landmarks_raw[:, 0::2] * variance[0] * priors[:, 2:3]
        )
        landmarks[:, 1::2] = (
            priors[:, 1:2]
            + landmarks_raw[:, 1::2] * variance[0] * priors[:, 3:4]
        )
        landmarks = np.clip(landmarks, 0.0, 1.0)

        detections: list[FaceDetection] = []

        for box, score, lm in zip(boxes_xyxy, scores, landmarks):
            x1, y1, x2, y2 = [float(v) for v in box]

            if x2 <= x1 or y2 <= y1:
                continue

            face_landmarks = [
                (float(lm[i]), float(lm[i + 1]))
                for i in range(0, 10, 2)
            ]

            detections.append(FaceDetection(
                bbox=(x1, y1, x2, y2),
                confidence=float(score),
                landmarks=face_landmarks,
            ))

        return nms_faces(detections, self.nms_threshold)


class ArcFaceTRT:
    """
    ArcFace TensorRT adapter.

    Default preprocessing:
        BGR -> RGB
        align/crop to 112x112
        (img - 127.5) / 128.0
        output embedding L2-normalized

    Layout:
        "nhwc" -> (1, 112, 112, 3)
        "chw"  -> (1, 3, 112, 112)
    """

    REFERENCE_LANDMARKS = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float32)

    def __init__(
        self,
        *,
        engine_path: str,
        input_name: str,
        input_layout: str = "nhwc",
        input_width: int = 112,
        input_height: int = 112,
    ):
        from ..utils.trt_wrapper import TRTModel  # adjust import if packaged differently

        self.model = TRTModel(engine_path)
        self.input_name = input_name
        self.input_layout = input_layout.lower().strip()
        self.input_width = input_width
        self.input_height = input_height

        if self.input_layout not in {"nhwc", "chw"}:
            raise ValueError("--arcface-layout must be 'nhwc' or 'chw'")

    def embed_track(self, frame_bgr: np.ndarray, track: FaceTrack) -> np.ndarray | None:
        face = self._aligned_or_cropped_face(frame_bgr, track.bbox, track.landmarks)
        if face is None:
            return None
        return self.embed_face_crop(face)

    def embed_detection(self, frame_bgr: np.ndarray, detection: FaceDetection) -> np.ndarray | None:
        face = self._aligned_or_cropped_face(frame_bgr, detection.bbox, detection.landmarks)
        if face is None:
            return None
        return self.embed_face_crop(face)

    def embed_detections(
        self,
        frame_bgr: np.ndarray,
        detections: list[FaceDetection],
    ) -> list[np.ndarray | None]:
        """Embed selected detections in one inference when the engine supports it."""
        results: list[np.ndarray | None] = [None] * len(detections)
        prepared: list[tuple[int, np.ndarray]] = []
        for index, detection in enumerate(detections):
            face = self._aligned_or_cropped_face(
                frame_bgr, detection.bbox, detection.landmarks
            )
            if face is not None:
                prepared.append((index, face))
        if not prepared:
            return results

        batch_shape = self._input_shape(len(prepared))
        if len(prepared) == 1 or not self.model.supports_input_shape(
            self.input_name, batch_shape
        ):
            for index, face in prepared:
                outputs = self.model.infer(self.input_name, self._preprocess(face))
                if outputs:
                    embedding = np.asarray(next(iter(outputs.values()))).reshape(-1)
                    results[index] = l2_normalize(embedding.astype(np.float32))
            return results

        batch = self._allocate_input(batch_shape)
        for batch_index, (_, face) in enumerate(prepared):
            self._fill_preprocessed(face, batch[batch_index])

        outputs = self.model.infer(self.input_name, batch)
        if not outputs:
            return results
        raw = np.asarray(next(iter(outputs.values())))
        if raw.shape[0] != len(prepared):
            raise ValueError(
                f"ArcFace batch output mismatch: expected {len(prepared)}, got {raw.shape}"
            )
        for (index, _), embedding in zip(prepared, raw.reshape(len(prepared), -1)):
            results[index] = l2_normalize(embedding.astype(np.float32))
        return results

    def embed_face_crop(self, face_bgr_112: np.ndarray) -> np.ndarray | None:
        input_tensor = self._preprocess(face_bgr_112)
        outputs = self.model.infer(self.input_name, input_tensor)

        if not outputs:
            return None

        embedding = np.asarray(next(iter(outputs.values()))).reshape(-1).astype(np.float32)
        return l2_normalize(embedding)

    def _aligned_or_cropped_face(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
        landmarks: list[tuple[float, float]] | None,
    ) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]

        if landmarks and len(landmarks) >= 5:
            src = np.array(
                [[lm[0] * w, lm[1] * h] for lm in landmarks[:5]],
                dtype=np.float32,
            )

            matrix, _ = cv2.estimateAffinePartial2D(
                src,
                self.REFERENCE_LANDMARKS,
                method=cv2.LMEDS,
            )

            if matrix is not None:
                return cv2.warpAffine(
                    frame_bgr,
                    matrix,
                    (self.input_width, self.input_height),
                    flags=cv2.INTER_LINEAR,
                    borderValue=0.0,
                )

        x1, y1, x2, y2 = bbox
        px1 = int(x1 * w)
        py1 = int(y1 * h)
        px2 = int(x2 * w)
        py2 = int(y2 * h)

        bw = px2 - px1
        bh = py2 - py1
        if bw <= 0 or bh <= 0:
            return None

        pad_x = int(bw * 0.22)
        pad_y = int(bh * 0.22)

        px1 = max(0, px1 - pad_x)
        py1 = max(0, py1 - pad_y)
        px2 = min(w, px2 + pad_x)
        py2 = min(h, py2 + pad_y)

        crop = frame_bgr[py1:py2, px1:px2]
        if crop.size == 0:
            return None

        return cv2.resize(crop, (self.input_width, self.input_height))

    def _preprocess(self, face_bgr_112: np.ndarray) -> np.ndarray:
        if face_bgr_112.shape[:2] != (self.input_height, self.input_width):
            face_bgr_112 = cv2.resize(
                face_bgr_112, (self.input_width, self.input_height)
            )
        tensor = self._allocate_input(self._input_shape(1))
        self._fill_preprocessed(face_bgr_112, tensor[0])
        return tensor

    def _input_shape(self, batch_size: int) -> tuple[int, ...]:
        if self.input_layout == "chw":
            return (batch_size, 3, self.input_height, self.input_width)
        return (batch_size, self.input_height, self.input_width, 3)

    def _allocate_input(self, shape: tuple[int, ...]) -> np.ndarray:
        if hasattr(self.model, "input_array"):
            return self.model.input_array(self.input_name, shape)
        return np.empty(shape, dtype=np.float32)

    def _fill_preprocessed(self, face_bgr: np.ndarray, target: np.ndarray) -> None:
        for output_channel, source_channel in enumerate((2, 1, 0)):
            destination = (
                target[output_channel]
                if self.input_layout == "chw"
                else target[..., output_channel]
            )
            np.subtract(
                face_bgr[..., source_channel],
                127.5,
                out=destination,
                casting="unsafe",
            )
            np.multiply(destination, 1.0 / 128.0, out=destination)



class MobileGazeTRT:
    """
    MobileGaze TensorRT adapter.

    Assumptions for v1:
    - Input is a face crop from a tracked face bbox.
    - Output is either:
        * two values: yaw, pitch
        * three values: x, y, z gaze vector
        * more values, where the first 2 or 3 are gaze outputs

    Because MobileGaze exports vary, this adapter is deliberately conservative.
    It normalizes preprocessing and exposes a simple estimate_track() method.

    Coordinate conventions:
    - bbox is normalized x1, y1, x2, y2.
    - yaw/pitch are model-native unless you set output_mode.
    - gaze_at_camera is a heuristic, not identity or intent.
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        *,
        engine_path: str,
        input_name: str,
        input_width: int = 224,
        input_height: int = 224,
        input_layout: str = "chw",
        color_order: str = "rgb",
        normalize: str = "imagenet",
        output_mode: str = "auto",
        gaze_at_camera_yaw_threshold: float = 0.18,
        gaze_at_camera_pitch_threshold: float = 0.18,
        crop_scale: float = 1.25,
    ):
        from ..utils.trt_wrapper import TRTModel

        self.model = TRTModel(engine_path)
        self.input_name = input_name
        self.input_width = input_width
        self.input_height = input_height
        self.input_layout = input_layout.lower().strip()
        self.color_order = color_order.lower().strip()
        self.normalize = normalize.lower().strip()
        self.output_mode = output_mode.lower().strip()
        self.gaze_at_camera_yaw_threshold = gaze_at_camera_yaw_threshold
        self.gaze_at_camera_pitch_threshold = gaze_at_camera_pitch_threshold
        self.crop_scale = crop_scale

        if self.input_layout not in {"nhwc", "chw"}:
            raise ValueError("--gaze-layout must be 'nhwc' or 'chw'")
        if self.color_order not in {"rgb", "bgr"}:
            raise ValueError("--gaze-color-order must be 'rgb' or 'bgr'")
        if self.normalize not in {"imagenet", "zero_one", "minus_one_one", "none"}:
            raise ValueError(
                "--gaze-normalize must be one of: imagenet, zero_one, minus_one_one, none"
            )
        if self.output_mode not in {"auto", "yaw_pitch", "vector"}:
            raise ValueError("--gaze-output-mode must be one of: auto, yaw_pitch, vector")

    def estimate_track(
        self,
        frame_bgr: np.ndarray,
        track: FaceTrack,
    ) -> dict[str, Any] | None:
        crop = self._crop_face(frame_bgr, track.bbox)
        if crop is None:
            return None
        return self.estimate_face_crop(crop)

    def estimate_detection(
        self,
        frame_bgr: np.ndarray,
        detection: FaceDetection,
    ) -> dict[str, Any] | None:
        crop = self._crop_face(frame_bgr, detection.bbox)
        if crop is None:
            return None
        return self.estimate_face_crop(crop)

    def estimate_tracks(
        self,
        frame_bgr: np.ndarray,
        tracks: list[FaceTrack],
    ) -> dict[str, dict[str, Any]]:
        """Estimate gaze for due tracks with one dynamic-batch inference when possible."""
        prepared: list[tuple[FaceTrack, np.ndarray]] = []
        for track in tracks:
            crop = self._crop_face(frame_bgr, track.bbox)
            if crop is not None:
                prepared.append((track, crop))
        if not prepared:
            return {}

        batch_shape = self._input_shape(len(prepared))
        if len(prepared) == 1 or not self.model.supports_input_shape(
            self.input_name, batch_shape
        ):
            results: dict[str, dict[str, Any]] = {}
            for track, crop in prepared:
                outputs = self.model.infer(self.input_name, self._preprocess(crop))
                if not outputs:
                    continue
                raw = np.asarray(next(iter(outputs.values()))).reshape(-1).astype(
                    np.float32
                )
                if raw.size >= 2:
                    results[track.track_id] = self._postprocess(raw)
            return results

        batch = self._allocate_input(batch_shape)
        for batch_index, (_, crop) in enumerate(prepared):
            self._fill_preprocessed(crop, batch[batch_index])

        outputs = self.model.infer(self.input_name, batch)
        if not outputs:
            return {}
        raw_batch = np.asarray(next(iter(outputs.values())))
        if raw_batch.shape[0] != len(prepared):
            raise ValueError(
                f"gaze batch output mismatch: expected {len(prepared)}, got {raw_batch.shape}"
            )
        return {
            track.track_id: self._postprocess(raw.astype(np.float32).reshape(-1))
            for (track, _), raw in zip(
                prepared, raw_batch.reshape(len(prepared), -1)
            )
            if raw.size >= 2
        }

    def estimate_face_crop(self, face_bgr: np.ndarray) -> dict[str, Any] | None:
        input_tensor = self._preprocess(face_bgr)
        outputs = self.model.infer(self.input_name, input_tensor)

        if not outputs:
            return None

        raw = np.asarray(next(iter(outputs.values()))).reshape(-1).astype(np.float32)
        if raw.size < 2:
            return None

        return self._postprocess(raw)

    def _crop_face(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox

        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)

        if bw <= 0.0 or bh <= 0.0:
            return None

        side_x = bw * self.crop_scale
        side_y = bh * self.crop_scale

        nx1 = cx - side_x * 0.5
        ny1 = cy - side_y * 0.5
        nx2 = cx + side_x * 0.5
        ny2 = cy + side_y * 0.5

        px1 = int(max(0, min(w - 1, round(nx1 * w))))
        py1 = int(max(0, min(h - 1, round(ny1 * h))))
        px2 = int(max(0, min(w, round(nx2 * w))))
        py2 = int(max(0, min(h, round(ny2 * h))))

        if px2 <= px1 or py2 <= py1:
            return None

        crop = frame_bgr[py1:py2, px1:px2]
        if crop.size == 0:
            return None

        return cv2.resize(crop, (self.input_width, self.input_height))

    def _preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        if face_bgr.shape[:2] != (self.input_height, self.input_width):
            face_bgr = cv2.resize(face_bgr, (self.input_width, self.input_height))
        tensor = self._allocate_input(self._input_shape(1))
        self._fill_preprocessed(face_bgr, tensor[0])
        return tensor

    def _input_shape(self, batch_size: int) -> tuple[int, ...]:
        if self.input_layout == "chw":
            return (batch_size, 3, self.input_height, self.input_width)
        return (batch_size, self.input_height, self.input_width, 3)

    def _allocate_input(self, shape: tuple[int, ...]) -> np.ndarray:
        if hasattr(self.model, "input_array"):
            return self.model.input_array(self.input_name, shape)
        return np.empty(shape, dtype=np.float32)

    def _fill_preprocessed(self, face_bgr: np.ndarray, target: np.ndarray) -> None:
        source_channels = (2, 1, 0) if self.color_order == "rgb" else (0, 1, 2)
        for output_channel, source_channel in enumerate(source_channels):
            destination = (
                target[output_channel]
                if self.input_layout == "chw"
                else target[..., output_channel]
            )
            np.copyto(destination, face_bgr[..., source_channel], casting="unsafe")
            if self.normalize == "imagenet":
                np.multiply(destination, 1.0 / 255.0, out=destination)
                np.subtract(
                    destination, self.IMAGENET_MEAN[output_channel], out=destination
                )
                np.multiply(
                    destination,
                    1.0 / self.IMAGENET_STD[output_channel],
                    out=destination,
                )
            elif self.normalize == "zero_one":
                np.multiply(destination, 1.0 / 255.0, out=destination)
            elif self.normalize == "minus_one_one":
                np.multiply(destination, 1.0 / 127.5, out=destination)
                np.subtract(destination, 1.0, out=destination)

    def _postprocess(self, raw: np.ndarray) -> dict[str, Any]:
        mode = self.output_mode

        if mode == "auto":
            if raw.size >= 3:
                mode = "vector"
            else:
                mode = "yaw_pitch"

        result: dict[str, Any] = {
            "raw": raw.astype(float).tolist(),
        }

        if mode == "vector":
            vec = raw[:3].astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = vec / norm

            x, y, z = [float(v) for v in vec]
            yaw = float(math.atan2(x, max(1e-6, -z)))
            pitch = float(math.atan2(y, max(1e-6, math.sqrt(x * x + z * z))))

            result.update({
                "gaze_vector": [x, y, z],
                "gaze_yaw": yaw,
                "gaze_pitch": pitch,
            })

        else:
            yaw = float(raw[0])
            pitch = float(raw[1])

            result.update({
                "gaze_vector": None,
                "gaze_yaw": yaw,
                "gaze_pitch": pitch,
            })

        result["gaze_at_camera"] = (
            abs(result["gaze_yaw"]) <= self.gaze_at_camera_yaw_threshold
            and abs(result["gaze_pitch"]) <= self.gaze_at_camera_pitch_threshold
        )

        yaw_margin = max(
            0.0,
            1.0 - abs(result["gaze_yaw"]) / max(self.gaze_at_camera_yaw_threshold, 1e-6),
        )
        pitch_margin = max(
            0.0,
            1.0 - abs(result["gaze_pitch"]) / max(self.gaze_at_camera_pitch_threshold, 1e-6),
        )
        result["gaze_confidence"] = float(min(1.0, (yaw_margin + pitch_margin) * 0.5))

        return result


def nms_faces(detections: list[FaceDetection], threshold: float) -> list[FaceDetection]:
    if not detections:
        return []

    detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[FaceDetection] = []

    while detections:
        current = detections.pop(0)
        kept.append(current)
        detections = [
            det
            for det in detections
            if bbox_iou(current.bbox, det.bbox) < threshold
        ]

    return kept


def bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union
