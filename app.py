"""Ứng dụng demo phát hiện té ngã trong video – Nhóm 05, MAT3563.

Chạy:  streamlit run app.py
"""
from __future__ import annotations

import copy
import faulthandler
import sys
import tempfile
import time
import traceback
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

from fall_detect.events import fmt_time, lstm_rule, yolo_rule
from fall_detect.video import probe

BASE = Path(__file__).resolve().parent
SAMPLES = BASE / "samples"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

st.set_page_config(page_title="Phát hiện té ngã – Nhóm 05", page_icon="🚨", layout="wide")


def log(msg: str) -> None:
    """Ghi mốc tiến trình ra Terminal (run_mac.command lưu thêm vào run.log)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- cấu hình
@st.cache_data
def load_config() -> dict:
    cfg = yaml.safe_load((BASE / "config.yaml").read_text(encoding="utf-8"))
    cfg["yolo"]["weights"] = str(BASE / cfg["yolo"]["weights"])
    for v in cfg["lstm"]["variants"].values():
        v["weights"] = str(BASE / v["weights"])
    return cfg


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO11…")
def get_yolo(cfg_key: str, cfg: dict, device: str):
    from fall_detect.models import YoloDetector
    return YoloDetector(cfg, device)


@st.cache_resource(show_spinner="Đang nạp mô hình CNN+LSTM…")
def get_lstm(cfg_key: str, cfg: dict, device: str):
    from fall_detect.models import ClipClassifier
    return ClipClassifier(cfg, device)


@st.cache_resource
def get_device(pref: str) -> str:
    from fall_detect.models import pick_device
    return pick_device(pref)


cfg = load_config()
has_yolo = Path(cfg["yolo"]["weights"]).exists()
variants = {k: v for k, v in cfg["lstm"]["variants"].items() if Path(v["weights"]).exists()}
has_lstm = bool(variants)

# ----------------------------------------------------------------------------- thanh bên
with st.sidebar:
    st.header("⚙️ Thiết lập")
    options = []
    if has_yolo:
        options.append("M1 – YOLO11 + luật thời gian")
    if has_lstm:
        options.append("M2 – CNN + LSTM")
    if has_yolo and has_lstm:
        options.append("So sánh cả hai")
    if not options:
        st.error("Chưa có file trọng số mô hình. Xem hướng dẫn trong thư mục `weights/`.")
    method = st.radio("Phương pháp", options, index=len(options) - 1 if options else 0) if options else None
    use_yolo = method is not None and ("M1" in method or "cả hai" in method)
    use_lstm = method is not None and ("M2" in method or "cả hai" in method)

    variant = None
    if use_lstm:
        keys = list(variants)
        default = cfg["lstm"].get("default", keys[0])
        variant = st.selectbox("Phiên bản CNN+LSTM", keys, index=keys.index(default) if default in keys else 0,
                               format_func=lambda k: variants[k]["label"],
                               help="E1 ít báo nhầm hơn trên tập test; E2 bỏ sót ít hơn.")

    with st.expander("Tham số nâng cao"):
        if use_yolo:
            st.markdown("**M1 – YOLO11**")
            rule_conf = st.slider("Ngưỡng tin cậy người ngã (c)", 0.1, 0.9, float(cfg["yolo"]["rule_conf"]), 0.05,
                                  help="Box 'fallen' phải có độ tin cậy ≥ c mới được tính.")
            rule_tau = st.slider("Thời gian nằm liên tục để cảnh báo (τ, giây)", 0.2, 3.0,
                                 float(cfg["yolo"]["rule_tau_s"]), 0.1)
            sample_fps = st.select_slider("Số khung phân tích mỗi giây", [2, 3, 5, 10],
                                          value=int(cfg["yolo"]["sample_fps"]),
                                          help="Ít khung thì nhanh hơn, nhiều khung thì video kết quả mượt hơn.")
        if use_lstm:
            st.markdown("**M2 – CNN + LSTM**")
            lstm_thr = st.slider("Ngưỡng xác suất ngã", 0.1, 0.9, float(variants[variant]["threshold"]), 0.05,
                                 key=f"thr_{variant}", help="Mặc định là ngưỡng đã chọn trên tập val.")
            lstm_stride = st.select_slider("Bước trượt cửa sổ (giây)", [0.4, 0.6, 1.0, 1.6, 2.0],
                                           value=float(cfg["lstm"]["stride_s"]))
    st.caption(f"Thiết bị tính toán: **{get_device(cfg.get('device', 'auto'))}**")
    st.caption("Mô hình: " + ("✅" if has_yolo else "❌") + " YOLO11 · " + ("✅" if has_lstm else "❌") + " CNN+LSTM")

# ----------------------------------------------------------------------------- nội dung chính
st.title("🚨 Phát hiện té ngã trong video giám sát")
st.caption("Nhóm 05 · Một số vấn đề chọn lọc về Thị giác máy tính (MAT3563)")

tab_run, tab_eval, tab_about = st.tabs(["Phát hiện té ngã", "Kết quả thực nghiệm", "Giới thiệu"])


@st.cache_data
def load_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đọc các bảng kết quả test xuất từ hai notebook (thư mục results/)."""
    r = BASE / "results"
    m1 = pd.read_csv(r / "yolo_video_report.csv")
    m1["Precision"] = m1["TP"] / (m1["TP"] + m1["FP"]).where(lambda x: x > 0)
    m1 = m1.rename(columns={"source": "Nguồn", "n": "Số video"}).assign(**{"Phương pháp": "M1 – YOLO11"})

    cols = {"accuracy": "Accuracy", "precision": "Precision", "sensitivity": "Sensitivity",
            "specificity": "Specificity", "f1": "F1", "n_videos": "Số video"}
    allv = pd.read_csv(r / "lstm_test_results.csv").assign(source="ALL")
    m2 = pd.concat([allv, pd.read_csv(r / "lstm_by_source.csv")], ignore_index=True)
    m2["Phương pháp"] = m2["experiment"].map({"E1_frozen": "M2 – E1 (CNN đóng băng)",
                                              "E2_finetune": "M2 – E2 (CNN tinh chỉnh)"})
    m2 = m2.rename(columns={**cols, "source": "Nguồn"})

    keep = ["Phương pháp", "Nguồn", "Số video", "Accuracy", "Precision", "Sensitivity", "Specificity",
            "F1", "TP", "FP", "TN", "FN"]
    both = pd.concat([m1[keep], m2[keep]], ignore_index=True)
    return both, pd.read_csv(r / "yolo_frame_report.csv"), pd.read_csv(r / "yolo_latency_report.csv")


with tab_eval:
    if not (BASE / "results").exists():
        st.info("Chưa có thư mục `results/` chứa bảng kết quả.")
    else:
        both, frame_rep, lat_rep = load_results()
        names = {"ALL": "Toàn bộ test", "nhom05": "Nhóm 05 (tự quay)", "le2i": "Le2i", "urfd": "URFD"}
        src = st.radio("Tập kiểm thử", list(names), format_func=names.get, horizontal=True)
        tbl = both[both["Nguồn"] == src].drop(columns="Nguồn")
        metric_cols = ["Accuracy", "Precision", "Sensitivity", "Specificity", "F1"]
        st.dataframe(tbl.style.format({c: "{:.3f}" for c in metric_cols}, na_rep="–"),
                     hide_index=True, width="stretch")
        long = tbl.melt("Phương pháp", metric_cols, var_name="Chỉ số", value_name="Giá trị")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("Chỉ số:N", sort=metric_cols, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Phương pháp:N",
            y=alt.Y("Giá trị:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Phương pháp:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Phương pháp", "Chỉ số", alt.Tooltip("Giá trị:Q", format=".3f")]
        ).properties(height=300), width="stretch")
        st.warning("**Hai phương pháp được chấm theo cách khác nhau.** M1 chấm theo luật thời gian trên chuỗi khung "
                   "của video (3 khung/giây); M2 chấm trên **một clip 3,2 s cắt sẵn** cho mỗi video. Khi M2 quét cửa sổ "
                   "trượt trên video dài, số báo nhầm có thể cao hơn bảng này.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**M1 – chất lượng phát hiện mức khung hình**")
            st.dataframe(frame_rep.rename(columns={"source": "Nguồn", "n_img": "Số ảnh", "mAP50_95": "mAP50-95"}),
                         hide_index=True, width="stretch")
        with c2:
            st.markdown("**M1 – độ trễ cảnh báo so với lúc chạm sàn (giây)**")
            st.dataframe(lat_rep.rename(columns={"source": "Nguồn", "n_TP_fall": "Số video phát hiện đúng",
                                                 "delay_median_s": "Trung vị", "delay_mean_s": "Trung bình",
                                                 "delay_min_s": "Nhỏ nhất", "delay_max_s": "Lớn nhất"}),
                         hide_index=True, width="stretch")

with tab_about:
    st.markdown("""
**Bài toán.** Đầu vào là một video giám sát (có thể nhiều người). Hệ thống cho biết video có người té ngã
hay không, thời điểm cảnh báo, và vị trí người ngã trên từng khung hình.

**Hai phương pháp**
- **M1 – YOLO11 + luật thời gian:** YOLO11 (fine-tune từ COCO) phát hiện từng người kèm trạng thái
  `fallen` (đang nằm trên sàn sau khi ngã) hoặc `not_fallen`. Video được cảnh báo khi có người `fallen`
  liên tục ít nhất **τ giây** với độ tin cậy ≥ **c**. M1 chỉ ra được *người nào* ngã.
- **M2 – CNN + LSTM:** mỗi clip 16 khung trong 3,2 giây được MobileNetV4-Conv-Small trích đặc trưng từng khung,
  LSTM (128) học chuyển động theo thời gian và cho xác suất có cú ngã. Video dài được quét bằng cửa sổ trượt.
  Hai phiên bản: E1 đóng băng CNN, E2 tinh chỉnh các khối cuối của CNN.

**Dữ liệu huấn luyện.** 198 video tự quay (Fall / noFall, 43 % có từ 2 người trở lên); kiểm thử thêm trên
URFD và Le2i. Mô hình chạy tốt nhất với camera và bối cảnh giống dữ liệu huấn luyện; với góc camera rất cao
(trần nhà) kết quả có thể kém hơn.
""")

with tab_run:
    col_in, col_hint = st.columns([3, 2])
    with col_in:
        source = st.radio("Nguồn video", ["Tải video lên", "Dùng video mẫu"], horizontal=True)
        video_path, video_name = None, None
        if source == "Tải video lên":
            up = st.file_uploader("Chọn video (mp4, mov, avi, mkv)", type=[e[1:] for e in VIDEO_EXT])
            if up is not None:
                # tên theo mã file tải lên: mỗi lần giao diện vẽ lại không ghi thêm bản sao mới
                tmp = Path(tempfile.gettempdir()) / f"upload_{up.file_id}{Path(up.name).suffix.lower()}"
                if not tmp.exists():
                    tmp.write_bytes(up.getbuffer())
                video_path, video_name = str(tmp), up.name
        else:
            samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in VIDEO_EXT) if SAMPLES.exists() else []
            if samples:
                pick = st.selectbox("Video mẫu", samples, format_func=lambda p: p.name)
                video_path, video_name = str(pick), pick.name
            else:
                st.info("Chưa có video mẫu. Đặt vài file .mp4 vào thư mục `samples/`.")
    with col_hint:
        st.markdown("""
**Cách dùng**
1. Tải video lên hoặc chọn video mẫu.
2. Chọn phương pháp ở thanh bên trái.
3. Bấm **Phân tích video** và đợi thanh tiến trình chạy xong.
""")

    if video_path:
        try:
            info = probe(video_path)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        duration = min(info.duration, float(cfg["video"]["max_duration_s"]))
        c1, c2 = st.columns([3, 2])
        with c1:
            st.video(video_path)
        with c2:
            st.markdown(f"**{video_name}**  \nThời lượng: {fmt_time(info.duration)} · "
                        f"{info.width}×{info.height} · {info.fps:.0f} fps")
            if info.duration > duration:
                st.warning(f"Video dài hơn {fmt_time(duration)}, chỉ phân tích {fmt_time(duration)} đầu.")
            if use_lstm and info.duration < float(cfg["lstm"]["clip_sec"]):
                st.warning("Video ngắn hơn 3,2 s: M2 phải lặp khung cuối nên kết quả kém tin cậy.")
            run = st.button("▶️ Phân tích video", type="primary", disabled=method is None, width="stretch")
    else:
        run = False

    if run:
        device = get_device(cfg.get("device", "auto"))
        bar = st.progress(0.0, "Bắt đầu…")
        events, yres, lres, timing = [], None, None, {}
        log(f"Bắt đầu phân tích: {video_name} | thiết bị={device} | {info.width}x{info.height} "
            f"{info.fps:.1f} fps {info.duration:.1f} s")
        # nếu quá 120 s chưa xong, in vị trí đang chạy của mọi luồng (để tìm chỗ bị treo)
        watch = sys.__stderr__ is not None
        if watch:
            faulthandler.dump_traceback_later(120, file=sys.__stderr__)
        try:
            if use_yolo:
                ycfg = copy.deepcopy(cfg["yolo"])
                ycfg["det_conf"] = min(float(ycfg["det_conf"]), rule_conf)   # luật cần thấy box từ ngưỡng c
                log("M1: nạp YOLO11")
                det = get_yolo(ycfg["weights"], ycfg, device)
                log("M1: suy luận")
                yres = det.run(info, duration, sample_fps, progress=lambda p, m: bar.progress(min(p, 1.0) * 0.45, m))
                events += yolo_rule(yres.times, yres.fallen_conf, rule_conf, rule_tau, sample_fps)
                timing["M1 – YOLO11"] = yres.seconds
            if use_lstm:
                lcfg = {k: cfg["lstm"][k] for k in ("clip_sec", "batch")}
                lcfg.update(weights=variants[variant]["weights"], stride_s=lstm_stride)
                log("M2: nạp CNN+LSTM")
                clf = get_lstm(lcfg["weights"], lcfg, device)
                log("M2: suy luận")
                lres = clf.run(info, duration, progress=lambda p, m: bar.progress(0.45 + min(p, 1.0) * 0.35, m))
                events += lstm_rule(lres.starts, lres.probs, float(lcfg["clip_sec"]), lstm_thr, duration)
                timing["M2 – CNN+LSTM"] = lres.seconds

            log("Dựng video kết quả")
            from fall_detect.render import render
            out_path = str(Path(tempfile.gettempdir()) / f"result_{int(time.time())}.mp4")
            out_fps = min(10.0, info.fps)
            render(info, duration, out_path, out_fps, int(cfg["video"]["output_max_side"]), yres, lres,
                   sorted(events, key=lambda e: e.alert_s), lstm_thr if use_lstm else 0.5,
                   float(cfg["lstm"]["clip_sec"]), progress=lambda p, m: bar.progress(0.8 + p * 0.2, m),
                   rule_conf=rule_conf if use_yolo else 0.5)
            bar.progress(1.0, "Xong")
            log("Xong")
            st.session_state["result"] = dict(name=video_name, events=events, yres=yres, lres=lres,
                                              timing=timing, out=out_path, duration=duration,
                                              rule_conf=rule_conf if use_yolo else None,
                                              lstm_thr=lstm_thr if use_lstm else None,
                                              use_yolo=use_yolo, use_lstm=use_lstm)
        except Exception as e:  # hiển thị lỗi thân thiện cho người dùng
            traceback.print_exc()
            bar.empty()
            st.error(f"Không phân tích được video: {e}")
        finally:
            if watch:
                faulthandler.cancel_dump_traceback_later()

    # ------------------------------------------------------------------------- kết quả
    res = st.session_state.get("result")
    if res and video_name == res["name"]:
        st.divider()
        st.subheader("Kết quả")
        events = sorted(res["events"], key=lambda e: e.alert_s)
        methods = [m for m, u in (("M1 – YOLO11", res["use_yolo"]), ("M2 – CNN+LSTM", res["use_lstm"])) if u]

        cols = st.columns(len(methods))
        for col, m in zip(cols, methods):
            ev = [e for e in events if e.method == m]
            with col:
                if ev:
                    col.error(f"**{m}: PHÁT HIỆN TÉ NGÃ**  \n"
                              + ", ".join(f"lúc {fmt_time(e.alert_s)}" for e in ev[:5])
                              + (" …" if len(ev) > 5 else ""))
                else:
                    col.success(f"**{m}: Không phát hiện té ngã**")
                col.caption(f"Thời gian xử lý: {res['timing'].get(m, 0):.1f} s")

        v1, v2 = st.columns([3, 2])
        with v1:
            st.markdown("**Video kết quả** (đỏ = người đã ngã, cam = nghi ngờ nhưng dưới ngưỡng c, xanh = không ngã)")
            st.video(res["out"])
            with open(res["out"], "rb") as f:
                st.download_button("Tải video kết quả", f, file_name=f"ket_qua_{Path(res['name']).stem}.mp4")
        with v2:
            st.markdown("**Các sự kiện té ngã**")
            if events:
                df_ev = pd.DataFrame([{
                    "Phương pháp": e.method.split(" ")[0], "Cảnh báo lúc": fmt_time(e.alert_s),
                    "Từ": fmt_time(e.start_s), "Đến": fmt_time(e.end_s), "Tin cậy": round(e.score, 2)}
                    for e in events])
                st.dataframe(df_ev, hide_index=True, width="stretch")
                st.download_button("Tải danh sách sự kiện (CSV)", df_ev.to_csv(index=False).encode("utf-8-sig"),
                                   file_name=f"su_kien_{Path(res['name']).stem}.csv")
            else:
                st.write("Không có sự kiện nào.")

        # Biểu đồ theo thời gian
        st.markdown("**Diễn biến theo thời gian**")
        layers = []
        if res["yres"] is not None:
            y = res["yres"]
            d1 = pd.DataFrame({"Thời gian (s)": y.times, "Giá trị": y.fallen_conf,
                               "Đường": "M1: độ tin cậy người ngã cao nhất"})
            layers.append(d1)
        if res["lres"] is not None and len(res["lres"].starts):
            l = res["lres"]
            ends = (l.starts + float(cfg["lstm"]["clip_sec"])).clip(max=res["duration"])
            d2 = pd.DataFrame({"Thời gian (s)": ends, "Giá trị": l.probs,
                               "Đường": "M2: xác suất ngã của cửa sổ (tại cuối cửa sổ)"})
            layers.append(d2)
        if layers:
            data = pd.concat(layers)
            line = alt.Chart(data).mark_line(point=True).encode(
                x=alt.X("Thời gian (s):Q", title="Thời gian (s)"), y=alt.Y("Giá trị:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Đường:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=0, direction="vertical")))
            chart = line
            if events:
                ev_df = pd.DataFrame([{"t": e.alert_s, "Phương pháp": e.method} for e in events])
                rules = alt.Chart(ev_df).mark_rule(color="red", strokeDash=[4, 3]).encode(
                    x=alt.X("t:Q", title="Thời gian (s)"), tooltip=["Phương pháp", "t"])
                chart = line + rules
            st.altair_chart(chart.properties(height=260), width="stretch")
            st.caption("Vạch đỏ đứt: thời điểm phát cảnh báo.")
