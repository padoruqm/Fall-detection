"""Đọc video, lấy mẫu khung hình, letterbox và ghi video H.264 cho trình duyệt."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    fps: float
    n_frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


def probe(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Không mở được video. Hãy thử định dạng mp4/mov/avi khác.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if not fps or fps != fps or fps > 240:  # NaN hoặc giá trị lỗi
        fps = 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return VideoInfo(path, float(fps), max(n, 0), w, h)


def sample_times(duration: float, fps: float) -> np.ndarray:
    """Các mốc thời gian lấy mẫu đều nhau với tần số fps."""
    n = max(1, int(math.floor(duration * fps)))
    return np.arange(n) / fps


def iter_frames_at(info: VideoInfo, times: np.ndarray) -> Iterator[tuple[float, np.ndarray]]:
    """Đọc tuần tự một lần, trả về (thời điểm, khung BGR) gần nhất với mỗi mốc."""
    cap = cv2.VideoCapture(info.path)
    targets = [int(round(t * info.fps)) for t in times]
    k, idx = 0, 0
    while k < len(targets):
        ok = cap.grab()
        if not ok:
            break
        if idx >= targets[k]:
            ok, frame = cap.retrieve()
            if ok:
                # nhiều mốc có thể trùng cùng một khung khi fps video thấp
                while k < len(targets) and idx >= targets[k]:
                    yield float(times[k]), frame
                    k += 1
        idx += 1
    cap.release()


def letterbox(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """Đưa về size×size giữ tỉ lệ, viền đen; trả về RGB uint8 (giống lúc đóng gói clip)."""
    h, w = img_bgr.shape[:2]
    k = size / max(h, w)
    nh, nw = max(1, round(h * k)), max(1, round(w * k))
    out = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    k = min(1.0, max_side / max(h, w))
    nw, nh = int(w * k) // 2 * 2, int(h * k) // 2 * 2  # H.264 cần kích thước chẵn
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return img


class H264Writer:
    """Ghi mp4 H.264 (phát được trên trình duyệt) bằng ffmpeg đi kèm imageio-ffmpeg."""

    def __init__(self, path: str, fps: float):
        import imageio.v2 as imageio
        self._w = imageio.get_writer(path, fps=fps, codec="libx264", quality=7,
                                     pixelformat="yuv420p", macro_block_size=2,
                                     ffmpeg_log_level="error")

    def write(self, frame_bgr: np.ndarray) -> None:
        self._w.append_data(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    def close(self) -> None:
        self._w.close()
