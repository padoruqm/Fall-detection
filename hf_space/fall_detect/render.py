"""Vẽ kết quả lên video: box của M1, xác suất của M2, băng cảnh báo khi có sự kiện."""
from __future__ import annotations

import numpy as np
import cv2

from .events import FallEvent, fmt_time
from .models import LstmResult, YoloResult
from .video import H264Writer, VideoInfo, iter_frames_at, resize_max_side, sample_times

RED, GREEN, WHITE, BLACK = (60, 60, 230), (90, 180, 60), (255, 255, 255), (0, 0, 0)
ORANGE = (0, 150, 240)   # fallen nhưng độ tin cậy dưới ngưỡng c: chưa tính vào luật cảnh báo


def _label(img, text, x, y, color, scale):
    th = max(1, int(round(scale * 2)))
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    y = max(y, h + 4)
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, th, cv2.LINE_AA)


def render(info: VideoInfo, duration: float, out_path: str, out_fps: float, max_side: int,
           yolo: YoloResult | None, lstm: LstmResult | None, events: list[FallEvent],
           lstm_thr: float = 0.5, clip_sec: float = 3.2, progress=None, rule_conf: float = 0.5) -> None:
    times = sample_times(duration, out_fps)
    writer = H264Writer(out_path, out_fps)
    try:
        for k, (t, frame) in enumerate(iter_frames_at(info, times)):
            h0, w0 = frame.shape[:2]
            img = resize_max_side(frame, max_side)
            sx, sy = img.shape[1] / w0, img.shape[0] / h0
            scale = max(0.4, img.shape[1] / 1600)

            # Box của M1: dùng kết quả của mốc phân tích gần nhất không vượt quá t
            if yolo is not None and len(yolo.times):
                i = int(np.searchsorted(yolo.times, t + 1e-6) - 1)
                if i >= 0:
                    for x1, y1, x2, y2, c, cls in yolo.boxes[i]:
                        fallen = int(cls) == yolo.fallen_id
                        col = GREEN if not fallen else (RED if c >= rule_conf else ORANGE)
                        p1, p2 = (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy))
                        cv2.rectangle(img, p1, p2, col, max(2, int(scale * 4)))
                        _label(img, f"{yolo.names.get(int(cls), int(cls))} {c:.2f}", p1[0], p1[1], col, scale)

            # Xác suất của M2: cửa sổ gần nhất kết thúc trước t
            if lstm is not None and len(lstm.starts):
                ends = np.minimum(lstm.starts + clip_sec, times[-1])   # cửa sổ cuối vẫn được hiện
                j = int(np.searchsorted(ends, t + 1e-6) - 1)
                if j >= 0:
                    p = float(lstm.probs[j])
                    _label(img, f"CNN+LSTM P(fall) = {p:.2f}", 8, img.shape[0] - 10,
                           RED if p >= lstm_thr else (120, 120, 120), scale)

            # Băng cảnh báo: từ lúc phát cảnh báo đến hết đoạn ngã
            active = [e for e in events if min(e.alert_s, times[-1]) <= t <= e.end_s + 1.0]
            if active:
                cv2.rectangle(img, (0, 0), (img.shape[1], int(48 * scale + 12)), RED, -1)
                who = " + ".join(sorted({e.method.split(' ')[0] for e in active}))
                cv2.putText(img, f"FALL DETECTED ({who})", (10, int(38 * scale + 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale * 1.3, WHITE, max(2, int(scale * 3)), cv2.LINE_AA)
            _label(img, fmt_time(t), img.shape[1] - int(160 * scale), img.shape[0] - 10, BLACK, scale)
            writer.write(img)
            if progress and k % 10 == 0:
                progress(k / len(times), f"Đang tạo video kết quả {k}/{len(times)}")
    finally:
        writer.close()
