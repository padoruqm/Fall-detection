"""Bản demo công khai trên Hugging Face Spaces (Gradio + ZeroGPU) – Nhóm 05, MAT3563.

Phần mô hình (thư mục fall_detect/) dùng chung với bản Streamlit chạy trên máy.
"""
import copy
import tempfile
import time
from pathlib import Path

import spaces  # phải import trước torch trên ZeroGPU

import gradio as gr
import pandas as pd
import torch
import yaml

from fall_detect.events import fmt_time, lstm_rule, yolo_rule
from fall_detect.models import ClipClassifier, YoloDetector
from fall_detect.render import render
from fall_detect.video import probe

BASE = Path(__file__).resolve().parent
CFG = yaml.safe_load((BASE / "config.yaml").read_text(encoding="utf-8"))
MAX_SECONDS = 60          # chỉ phân tích phần đầu của video dài hơn
MAX_UPLOAD = "100mb"
WORK = Path(tempfile.gettempdir()) / "fall_results"
WORK.mkdir(exist_ok=True)

M1, M2, BOTH = "M1 – YOLO11 + luật thời gian", "M2 – CNN + LSTM", "So sánh cả hai"
VARIANTS = CFG["lstm"]["variants"]
CLIP_SEC = float(CFG["lstm"]["clip_sec"])

# Nạp mô hình một lần khi khởi động (ZeroGPU yêu cầu đưa lên cuda ở mức module)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
YOLO_CFG = {**CFG["yolo"], "weights": str(BASE / CFG["yolo"]["weights"])}
YOLO_MODEL = YoloDetector(YOLO_CFG, DEVICE)
LSTM_MODELS = {
    k: ClipClassifier({"weights": str(BASE / v["weights"]), "clip_sec": CLIP_SEC,
                       "stride_s": float(CFG["lstm"]["stride_s"]), "batch": int(CFG["lstm"]["batch"])}, DEVICE)
    for k, v in VARIANTS.items()
}


@spaces.GPU(duration=30)
def infer(path: str, duration: float, method: str, variant: str, rule_conf: float):
    """Phần duy nhất dùng GPU. Trả về kết quả thô của các mô hình."""
    info = probe(path)
    yres = lres = None
    if method in (M1, BOTH):
        det = copy.copy(YOLO_MODEL)    # bản sao nông: đổi tham số mà không ảnh hưởng người khác
        det.cfg = {**YOLO_CFG, "det_conf": min(float(YOLO_CFG["det_conf"]), rule_conf)}
        yres = det.run(info, duration, float(YOLO_CFG["sample_fps"]))
    if method in (M2, BOTH):
        lres = LSTM_MODELS[variant].run(info, duration)
    return yres, lres


def sweep_old_files(max_age_s: int = 1800) -> None:
    for f in WORK.glob("*.mp4"):
        try:
            if time.time() - f.stat().st_mtime > max_age_s:
                f.unlink()
        except OSError:
            pass


def analyze(video, method, variant, rule_conf, rule_tau, lstm_thr, progress=gr.Progress()):
    if not video:
        raise gr.Error("Hãy tải một video lên trước.")
    sweep_old_files()
    try:
        info = probe(video)
    except ValueError as e:
        raise gr.Error(str(e))
    duration = min(info.duration, MAX_SECONDS)
    if duration <= 0:
        raise gr.Error("Không đọc được thời lượng video. Hãy thử file mp4 khác.")
    if info.duration > MAX_SECONDS:
        gr.Warning(f"Video dài hơn {MAX_SECONDS} giây, chỉ phân tích {MAX_SECONDS} giây đầu.")

    progress(0.1, "Đang chạy mô hình…")
    yres, lres = infer(video, duration, method, variant, float(rule_conf))

    events = []
    if yres is not None:
        events += yolo_rule(yres.times, yres.fallen_conf, rule_conf, rule_tau, float(YOLO_CFG["sample_fps"]))
    if lres is not None:
        events += lstm_rule(lres.starts, lres.probs, CLIP_SEC, lstm_thr, duration)
    events.sort(key=lambda e: e.alert_s)

    # tên file riêng cho mỗi lượt: người dùng cùng lúc không ghi đè video của nhau
    with tempfile.NamedTemporaryFile(dir=WORK, suffix=".mp4", delete=False) as tmp:
        out_path = tmp.name
    render(info, duration, out_path, min(10.0, info.fps), int(CFG["video"]["output_max_side"]), yres, lres,
           events, lstm_thr, CLIP_SEC, progress=lambda p, m: progress(0.5 + 0.5 * p, m), rule_conf=rule_conf)

    lines = []
    for name, used in (("M1 – YOLO11", yres is not None), ("M2 – CNN+LSTM", lres is not None)):
        if not used:
            continue
        ev = [e for e in events if e.method == name]
        if ev:
            lines.append(f"### 🔴 {name}: PHÁT HIỆN TÉ NGÃ\nlúc " + ", ".join(fmt_time(e.alert_s) for e in ev[:5]))
        else:
            lines.append(f"### 🟢 {name}: không phát hiện té ngã")

    table = pd.DataFrame(
        [[e.method, fmt_time(e.alert_s), fmt_time(e.start_s), fmt_time(e.end_s), round(e.score, 2)] for e in events],
        columns=["Phương pháp", "Cảnh báo lúc", "Từ", "Đến", "Tin cậy"])

    series = []
    if yres is not None:
        series.append(pd.DataFrame({"Thời gian (s)": yres.times, "Giá trị": yres.fallen_conf,
                                    "Đường": "M1: tin cậy người ngã"}))
    if lres is not None and len(lres.starts):
        series.append(pd.DataFrame({"Thời gian (s)": (lres.starts + CLIP_SEC).clip(max=duration),
                                    "Giá trị": lres.probs, "Đường": "M2: xác suất ngã"}))
    chart = pd.concat(series, ignore_index=True) if series else None
    return "\n\n".join(lines), out_path, table, chart


def results_table() -> pd.DataFrame:
    r = BASE / "results"
    m1 = pd.read_csv(r / "yolo_video_report.csv")
    m1["Precision"] = m1["TP"] / (m1["TP"] + m1["FP"]).where(lambda x: x > 0)
    m1 = m1.rename(columns={"source": "Nguồn", "n": "Số video"}).assign(**{"Phương pháp": "M1 – YOLO11"})
    allv = pd.read_csv(r / "lstm_test_results.csv").assign(source="ALL")
    m2 = pd.concat([allv, pd.read_csv(r / "lstm_by_source.csv")], ignore_index=True)
    m2["Phương pháp"] = m2["experiment"].map({"E1_frozen": "M2 – E1", "E2_finetune": "M2 – E2"})
    m2 = m2.rename(columns={"source": "Nguồn", "n_videos": "Số video", "accuracy": "Accuracy",
                            "precision": "Precision", "sensitivity": "Sensitivity",
                            "specificity": "Specificity", "f1": "F1"})
    cols = ["Nguồn", "Phương pháp", "Số video", "Accuracy", "Precision", "Sensitivity", "Specificity", "F1"]
    out = pd.concat([m1[cols], m2[cols]], ignore_index=True)
    order = {"ALL": 0, "nhom05": 1, "le2i": 2, "urfd": 3}
    return out.sort_values(["Nguồn", "Phương pháp"], key=lambda s: s.map(order) if s.name == "Nguồn" else s).round(3)


def default_threshold(variant):
    return float(VARIANTS[variant]["threshold"])


with gr.Blocks(title="Phát hiện té ngã – Nhóm 05", delete_cache=(600, 1800)) as demo:
    gr.Markdown("# 🚨 Phát hiện té ngã trong video giám sát\n"
                "Nhóm 05 · Một số vấn đề chọn lọc về Thị giác máy tính (MAT3563)")
    with gr.Tab("Phát hiện té ngã"):
        gr.Markdown(f"Video tối đa **{MAX_UPLOAD.upper()}**, chỉ phân tích **{MAX_SECONDS} giây** đầu. "
                    "Video được xử lý trên máy chủ Hugging Face và được xóa định kỳ; "
                    "không tải lên video của người chưa đồng ý.")
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Video đầu vào", sources=["upload"])
                method = gr.Radio([M1, M2, BOTH], value=BOTH, label="Phương pháp")
                variant = gr.Dropdown([(v["label"], k) for k, v in VARIANTS.items()],
                                      value=CFG["lstm"]["default"], label="Phiên bản CNN+LSTM")
                with gr.Accordion("Tham số nâng cao", open=False):
                    rule_conf = gr.Slider(0.1, 0.9, value=float(YOLO_CFG["rule_conf"]), step=0.05,
                                          label="M1: ngưỡng tin cậy người ngã (c)")
                    rule_tau = gr.Slider(0.2, 3.0, value=float(YOLO_CFG["rule_tau_s"]), step=0.1,
                                         label="M1: thời gian nằm liên tục để cảnh báo (τ, giây)")
                    lstm_thr = gr.Slider(0.1, 0.9, value=default_threshold(CFG["lstm"]["default"]), step=0.05,
                                         label="M2: ngưỡng xác suất ngã")
                button = gr.Button("▶️ Phân tích video", variant="primary")
            with gr.Column():
                summary = gr.Markdown()
                result = gr.Video(label="Video kết quả (đỏ = đã ngã, cam = dưới ngưỡng c, xanh = không ngã)")
        table = gr.Dataframe(label="Các sự kiện té ngã", interactive=False)
        chart = gr.LinePlot(x="Thời gian (s)", y="Giá trị", color="Đường", y_lim=[0, 1],
                            label="Diễn biến theo thời gian")
        variant.change(default_threshold, variant, lstm_thr)
        button.click(analyze, [video, method, variant, rule_conf, rule_tau, lstm_thr],
                     [summary, result, table, chart])
    with gr.Tab("Kết quả thực nghiệm"):
        gr.Markdown("**Hai phương pháp được chấm theo cách khác nhau.** M1 chấm theo luật thời gian trên chuỗi khung "
                    "của video; M2 chấm trên **một clip 3,2 s cắt sẵn** cho mỗi video. Không so sánh trực tiếp tuyệt đối.")
        gr.Dataframe(results_table(), interactive=False)

demo.queue(default_concurrency_limit=1, max_size=20)

if __name__ == "__main__":
    demo.launch(max_file_size=MAX_UPLOAD)
