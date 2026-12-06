"""Gộp kết quả theo thời gian thành sự kiện té ngã (không dùng theo vết)."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class FallEvent:
    method: str
    start_s: float      # bắt đầu đoạn bất thường
    alert_s: float      # thời điểm hệ thống phát cảnh báo
    end_s: float        # kết thúc đoạn
    score: float        # độ tin cậy lớn nhất trong đoạn

    def as_row(self) -> dict:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Các đoạn liên tiếp True: [(i_bắt_đầu, i_kết_thúc_bao_gồm), ...]."""
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def yolo_rule(times: np.ndarray, fallen_conf: np.ndarray, conf: float, tau_s: float,
              sample_fps: float) -> list[FallEvent]:
    """M1: cảnh báo khi có >= N khung liên tiếp chứa người fallen (độ tin cậy >= conf),
    N = ceil(tau * fps_lấy_mẫu). Mỗi đoạn liên tiếp đủ dài là một sự kiện."""
    n_need = max(1, math.ceil(tau_s * sample_fps))
    step = 1.0 / sample_fps
    events = []
    for a, b in runs(fallen_conf >= conf):
        if b - a + 1 >= n_need:
            events.append(FallEvent("M1 – YOLO11", float(times[a]), float(times[a + n_need - 1]),
                                    float(times[b] + step), float(fallen_conf[a:b + 1].max())))
    return events


def lstm_rule(starts: np.ndarray, probs: np.ndarray, clip_sec: float, thr: float,
              duration: float = math.inf) -> list[FallEvent]:
    """M2: các cửa sổ liên tiếp có xác suất >= thr được gộp thành một sự kiện;
    cảnh báo tại cuối cửa sổ đầu tiên vượt ngưỡng (lúc đó mới đủ dữ liệu)."""
    events = []
    for a, b in runs(probs >= thr):
        # video ngắn hơn một cửa sổ: mốc cảnh báo không được vượt quá độ dài video
        events.append(FallEvent("M2 – CNN+LSTM", float(starts[a]), float(min(starts[a] + clip_sec, duration)),
                                float(min(starts[b] + clip_sec, duration)), float(probs[a:b + 1].max())))
    return events


def fmt_time(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"
