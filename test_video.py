"""
test_video.py - Nhận diện xe + phát hiện sai làn (phiên bản nâng cấp)
Phần giao diện của Hoàng: Hiển thị Bounding Box, Tên xe, Confidence, Lane, WRONG LANE

Cải tiến so với bản gốc:
  - Đường dẫn model tự động (không hardcode Windows path)
  - Màu Bounding Box theo từng loại xe
  - Hiển thị: Tên xe + Confidence + Lane trên cùng 1 nhãn
  - Highlight WRONG LANE bằng khung đỏ + chữ đỏ nổi bật
  - Thông tin FPS và thống kê góc trên màn hình
  - Có thể lưu video output ra file

Cách dùng:
    python test_video.py                          ← dùng traffic.mp4 + model mặc định
    python test_video.py --video my_video.mp4
    python test_video.py --video v.mp4 --save     ← lưu kết quả ra output.mp4
    python test_video.py --video v.mp4 --lanes 4  ← chia 4 làn
    python test_video.py --wrong-lane 2           ← làn 2 là làn sai (default: làn 1)
"""

import cv2
import argparse
import os
import time
from pathlib import Path
from ultralytics import YOLO


# ── Cấu hình màu theo loại xe (BGR) ─────────────────────────────────
CLASS_COLORS = {
    "bus":       (0,   165, 255),   # Cam
    "car":       (0,   255,   0),   # Xanh lá
    "motorbike": (255, 200,   0),   # Vàng
}
DEFAULT_COLOR   = (200, 200, 200)   # Xám (class chưa biết)
WRONG_LANE_COLOR = (0,  0,  255)    # Đỏ

# ── Tìm file model tự động ───────────────────────────────────────────
def find_model() -> str:
    """Tìm file best.pt gần nhất theo thứ tự ưu tiên."""
    candidates = [
        "runs/detect/run/vehicle_detection-3/weights/best.pt",
        "runs/detect/run/vehicle_detection/weights/best.pt",
        "run/weight/best.pt",
        "best.pt",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # Tìm đệ quy
    for p in Path(".").rglob("best.pt"):
        return str(p)
    return None


def draw_label(img, text: str, x1: int, y1: int, color: tuple, font_scale=0.6, thickness=2):
    """Vẽ nhãn có nền màu phía trên bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    bg_x1 = x1
    bg_y1 = max(0, y1 - th - 2 * pad)
    bg_x2 = x1 + tw + 2 * pad
    bg_y2 = y1

    cv2.rectangle(img, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
    cv2.putText(img, text,
                (bg_x1 + pad, bg_y2 - pad),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_wrong_lane_label(img, x1: int, y1: int, x2: int, y2: int):
    """Vẽ chữ WRONG LANE lớn bên dưới bounding box."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    text = "WRONG LANE"
    font_scale = 0.65
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    tx = max(0, x1 + (x2 - x1 - tw) // 2)
    ty = y2 + th + 6

    # Nền đen bán trong suốt
    cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (tx, ty),
                font, font_scale, WRONG_LANE_COLOR, thickness, cv2.LINE_AA)


def draw_lane_lines(frame, num_lanes: int, wrong_lane: int):
    """Vẽ đường chia làn và nhãn làn phía trên."""
    h, w = frame.shape[:2]
    lane_w = w // num_lanes

    for i in range(1, num_lanes):
        x = lane_w * i
        cv2.line(frame, (x, 0), (x, h), (0, 255, 0), 2)

    # Nhãn tên làn
    for i in range(num_lanes):
        lane_num = i + 1
        cx = lane_w * i + lane_w // 2
        label = f"Lane {lane_num}"
        if lane_num == wrong_lane:
            label += " [WRONG]"
            color = WRONG_LANE_COLOR
        else:
            color = (0, 255, 0)
        cv2.putText(frame, label, (cx - 35, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_stats(frame, fps: float, counts: dict, wrong_count: int):
    """Vẽ thông tin FPS và thống kê số xe góc trên trái."""
    h, w = frame.shape[:2]
    # Nền mờ
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (200, 110), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    lines = [
        f"FPS: {fps:.1f}",
        f"Bus:       {counts.get('bus', 0)}",
        f"Car:       {counts.get('car', 0)}",
        f"Motorbike: {counts.get('motorbike', 0)}",
        f"Wrong:     {wrong_count}",
    ]
    for i, line in enumerate(lines):
        color = WRONG_LANE_COLOR if "Wrong" in line and wrong_count > 0 else (255, 255, 255)
        cv2.putText(frame, line, (8, 20 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


# ── Hàm chính ────────────────────────────────────────────────────────
def run(video_path: str, model_path: str, num_lanes: int, wrong_lane: int, save: bool):

    # Load model
    print(f"[INFO] Đang load model: {model_path}")
    model = YOLO(model_path)

    # Mở video
    print(f"[INFO] Đang mở video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Không mở được video: {video_path}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    lane_width = w // num_lanes

    print(f"[INFO] Video: {w}x{h} @ {orig_fps:.1f}fps  |  Làn sai: Lane {wrong_lane}/{num_lanes}")
    print("[INFO] Nhấn ESC hoặc Q để thoát")

    # Khởi VideoWriter nếu cần lưu
    writer = None
    if save:
        out_path = "output_detected.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, orig_fps, (w, h))
        print(f"[INFO] Đang lưu kết quả vào: {out_path}")

    fps_counter = 0
    fps_display = 0.0
    fps_timer = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Nhận diện YOLO ──────────────────────────────────────────
        results = model(frame, verbose=False)

        # ── Vẽ làn đường ────────────────────────────────────────────
        draw_lane_lines(frame, num_lanes, wrong_lane)

        # ── Đếm xe ──────────────────────────────────────────────────
        counts = {}
        wrong_count = 0

        # ── Vẽ từng xe ──────────────────────────────────────────────
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]

            color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)

            # Tâm xe → xác định làn
            center_x = (x1 + x2) // 2
            lane_num = min(center_x // lane_width + 1, num_lanes)
            lane_text = f"Lane {lane_num}"

            is_wrong = (lane_num == wrong_lane)
            if is_wrong:
                box_color = WRONG_LANE_COLOR
                wrong_count += 1
            else:
                box_color = color

            # Vẽ Bounding Box
            thickness = 3 if is_wrong else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

            # Vẽ tâm xe
            cv2.circle(frame, (center_x, (y1 + y2) // 2), 4, (0, 0, 255), -1)

            # Nhãn: Tên xe + Conf + Làn
            label = f"{cls_name} {conf:.0%} | {lane_text}"
            draw_label(frame, label, x1, y1, box_color)

            # Nhãn WRONG LANE
            if is_wrong:
                draw_wrong_lane_label(frame, x1, y1, x2, y2)

            # Đếm
            counts[cls_name] = counts.get(cls_name, 0) + 1

        # ── FPS ─────────────────────────────────────────────────────
        fps_counter += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 0.5:
            fps_display = fps_counter / elapsed
            fps_counter = 0
            fps_timer = time.time()

        # ── Thống kê góc trên trái ──────────────────────────────────
        draw_stats(frame, fps_display, counts, wrong_count)

        # ── Hiển thị ────────────────────────────────────────────────
        cv2.imshow("Vehicle Detection - WRONG LANE", frame)
        if writer:
            writer.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key in [27, ord("q"), ord("Q")]:  # ESC hoặc Q
            break

    cap.release()
    if writer:
        writer.release()
        print(f"[INFO] Đã lưu: output_detected.mp4")
    cv2.destroyAllWindows()
    print("[INFO] Kết thúc.")


# ── Entry point ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Nhận diện xe + phát hiện sai làn")
    parser.add_argument("--video",      default="traffic.mp4",  help="Đường dẫn video (mặc định: traffic.mp4)")
    parser.add_argument("--model",      default=None,           help="Đường dẫn file best.pt (tự tìm nếu để trống)")
    parser.add_argument("--lanes",      type=int, default=3,    help="Số làn đường (mặc định: 3)")
    parser.add_argument("--wrong-lane", type=int, default=1,    help="Làn bị coi là sai (mặc định: 1, tức làn ngược chiều)")
    parser.add_argument("--save",       action="store_true",    help="Lưu kết quả ra output_detected.mp4")
    args = parser.parse_args()

    # Tìm model
    model_path = args.model or find_model()
    if model_path is None:
        print("[ERROR] Không tìm thấy file best.pt. Hãy chỉ định --model path/to/best.pt")
        return

    run(
        video_path=args.video,
        model_path=model_path,
        num_lanes=args.lanes,
        wrong_lane=args.wrong_lane,
        save=args.save,
    )


if __name__ == "__main__":
    main()
