"""Nạp và chạy hai mô hình: M1 (YOLO11) và M2 (CNN + LSTM)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .video import VideoInfo, iter_frames_at, letterbox, sample_times

Progress = Callable[[float, str], None]


def pick_device(pref: str = "auto") -> str:
    import torch
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# =============================================================================
# M1 – YOLO11
# =============================================================================
@dataclass
class YoloResult:
    times: np.ndarray                    # mốc thời gian đã phân tích
    boxes: list[np.ndarray]              # mỗi mốc: (k, 6) = x1, y1, x2, y2, conf, cls
    fallen_conf: np.ndarray              # mỗi mốc: độ tin cậy lớn nhất của box fallen (0 nếu không có)
    n_fallen: np.ndarray                 # mỗi mốc: số box fallen (conf >= det_conf)
    n_person: np.ndarray
    names: dict = field(default_factory=dict)
    fallen_id: int = 0
    seconds: float = 0.0


class YoloDetector:
    def __init__(self, cfg: dict, device: str):
        from ultralytics import YOLO
        self.cfg = cfg
        self.device = device
        self.model = YOLO(cfg["weights"])
        names = self.model.names
        self.names = names if isinstance(names, dict) else dict(enumerate(names))
        wanted = str(cfg.get("fallen_class", "fallen")).lower()
        ids = [i for i, n in self.names.items() if str(n).lower() == wanted]
        if not ids:
            raise ValueError(f"Không tìm thấy lớp '{wanted}' trong mô hình YOLO. Các lớp: {self.names}")
        self.fallen_id = ids[0]

    def run(self, info: VideoInfo, duration: float, fps: float, progress: Progress | None = None) -> YoloResult:
        import time
        t0 = time.time()
        times = sample_times(duration, fps)
        bs = int(self.cfg.get("batch", 16))
        out_t, out_b, buf_t, buf_f = [], [], [], []

        def flush():
            res = self.model.predict(buf_f, imgsz=int(self.cfg.get("imgsz", 640)),
                                     conf=float(self.cfg.get("det_conf", 0.25)),
                                     device=self.device, verbose=False)
            for t, r in zip(buf_t, res):
                b = r.boxes
                if len(b):
                    arr = np.hstack([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None],
                                     b.cls.cpu().numpy()[:, None]]).astype(np.float32)
                else:
                    arr = np.zeros((0, 6), np.float32)
                out_t.append(t)
                out_b.append(arr)
            buf_t.clear()
            buf_f.clear()

        for t, frame in iter_frames_at(info, times):
            buf_t.append(t)
            buf_f.append(frame)
            if len(buf_f) >= bs:
                flush()
                if progress:
                    progress(len(out_t) / len(times), f"M1 – YOLO11: {len(out_t)}/{len(times)} khung hình")
        if buf_f:
            flush()

        fid = self.fallen_id
        fallen_conf = np.array([b[b[:, 5] == fid, 4].max() if (b[:, 5] == fid).any() else 0.0 for b in out_b])
        n_fallen = np.array([int((b[:, 5] == fid).sum()) for b in out_b])
        n_person = np.array([len(b) for b in out_b])
        return YoloResult(np.array(out_t), out_b, fallen_conf, n_fallen, n_person,
                          self.names, fid, time.time() - t0)


# =============================================================================
# M2 – CNN + LSTM
# =============================================================================
def build_fall_net(train_cfg: dict):
    """Kiến trúc đúng như lớp FallNet trong notebook cnn_lstm.ipynb:
    MobileNetV4-Conv-Small (timm, đầu ra 1280 chiều) -> LSTM 1 tầng -> Dropout + Linear."""
    import timm
    from torch import nn

    class FallNet(nn.Module):
        def __init__(self):
            super().__init__()
            # pretrained=False: trọng số CNN đã nằm trong checkpoint, không cần tải mạng
            self.cnn = timm.create_model(train_cfg["BACKBONE_NAME"], pretrained=False, num_classes=0)
            hidden = int(train_cfg["HIDDEN_SIZE"])
            self.lstm = nn.LSTM(input_size=1280, hidden_size=hidden, num_layers=1, batch_first=True)
            self.classifier = nn.Sequential(nn.Dropout(float(train_cfg["DROPOUT"])), nn.Linear(hidden, 1))

        def forward(self, x):                      # x: (B, T, C, H, W) -> logit (B,)
            b, t = x.shape[:2]
            z = self.cnn(x.flatten(0, 1)).reshape(b, t, -1)
            _, (h_n, _) = self.lstm(z)
            return self.classifier(h_n[-1]).squeeze(-1)

    return FallNet()


@dataclass
class LstmResult:
    starts: np.ndarray        # thời điểm bắt đầu mỗi cửa sổ
    probs: np.ndarray         # xác suất ngã mỗi cửa sổ
    seconds: float = 0.0


class ClipClassifier:
    def __init__(self, cfg: dict, device: str):
        import torch
        self.cfg = cfg
        self.device = device
        ckpt = torch.load(cfg["weights"], map_location="cpu", weights_only=True)
        train_cfg = ckpt["config"]
        if train_cfg.get("USE_PCA_FEATURES"):
            raise ValueError("Checkpoint được train với PCA, ứng dụng chỉ hỗ trợ bản không PCA.")
        self.clip_len = int(train_cfg["NUM_FRAMES"])
        self.img_size = int(train_cfg["IMG_SIZE"])
        model = build_fall_net(train_cfg)
        model.load_state_dict(ckpt["model_state"], strict=True)
        self.model = model.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 1, 3, 1, 1)

    def _forward(self, clips: np.ndarray) -> np.ndarray:
        """clips: (B, T, H, W, 3) uint8 RGB -> xác suất ngã (B,)."""
        import torch
        with torch.inference_mode():
            x = torch.from_numpy(clips).to(self.device).permute(0, 1, 4, 2, 3).float() / 255.0
            x = (x - self.mean) / self.std
            return torch.sigmoid(self.model(x)).reshape(-1).cpu().numpy()

    def run(self, info: VideoInfo, duration: float, progress: Progress | None = None) -> LstmResult:
        import time
        t0 = time.time()
        T = self.clip_len
        L = float(self.cfg.get("clip_sec", 3.2))
        S = self.img_size
        stride = float(self.cfg.get("stride_s", 1.0))
        fps = T / L                                  # 16 khung trong 3,2 s = 5 fps

        # Đọc video một lần ở đúng tần số của clip, dùng chung khung cho mọi cửa sổ
        grid = sample_times(duration, fps) + 0.5 / fps   # tâm mỗi ô thời gian, giống lúc đóng gói
        grid = grid[grid < duration]
        frames = []
        for k, (_, fr) in enumerate(iter_frames_at(info, grid)):
            frames.append(letterbox(fr, S))
            if progress and k % 25 == 0:
                progress(0.5 * k / max(1, len(grid)), f"M2 – đọc khung hình {k}/{len(grid)}")
        if not frames:
            return LstmResult(np.zeros(0), np.zeros(0), time.time() - t0)
        frames = np.stack(frames)
        if len(frames) < T:                            # video ngắn hơn một clip: lặp khung cuối
            frames = np.concatenate([frames, np.repeat(frames[-1:], T - len(frames), 0)])

        step = max(1, round(stride * fps))
        starts_idx = list(range(0, len(frames) - T + 1, step))
        if starts_idx[-1] != len(frames) - T:
            starts_idx.append(len(frames) - T)          # luôn phủ tới cuối video
        bs = int(self.cfg.get("batch", 8))
        probs = []
        for i in range(0, len(starts_idx), bs):
            idx = starts_idx[i:i + bs]
            probs.append(self._forward(np.stack([frames[j:j + T] for j in idx])))
            if progress:
                progress(0.5 + 0.5 * min(1.0, (i + bs) / len(starts_idx)),
                         f"M2 – CNN+LSTM: cửa sổ {min(i + bs, len(starts_idx))}/{len(starts_idx)}")
        return LstmResult(np.array(starts_idx) / fps, np.concatenate(probs), time.time() - t0)
