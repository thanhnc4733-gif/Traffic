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

Quy ước 4 làn (cố định), từ trái sang phải:
  Lane 1: xe máy - ngược chiều camera
  Lane 2: ô tô   - ngược chiều camera
  Lane 3: ô tô   - cùng chiều camera
  Lane 4: xe máy - cùng chiều camera
Đường chia làn giữa (giữa Lane 2 và Lane 3) luôn thẳng đứng (ranh giới 2 chiều xe).
2 đường chia làn còn lại xiên theo phối cảnh camera (thu hẹp ở trên, xoè ở dưới).
Một xe bị coi là WRONG LANE khi loại xe phát hiện được không khớp với loại xe quy định
của lane mà nó đang đứng (ví dụ: ô tô lọt vào lane xe máy, xe máy lọt vào lane ô tô).

Cách dùng:
    python test_video.py                          ← dùng traffic.mp4 + model mặc định
    python test_video.py --video my_video.mp4
    python test_video.py --video v.mp4 --save     ← lưu kết quả ra output.mp4
    python test_video.py --left-top 0.46 --left-bottom 0.12 --mid-x 0.50 --right-top 0.54 --right-bottom 0.90
        ← tự chỉnh vị trí 3 đường chia làn cho khớp góc quay camera thực tế
"""

# ── Quy định loại xe hợp lệ cho từng lane (1=trái nhất .. 4=phải nhất) ──
LANE_INFO = {
    1: {"types": {"motorbike"}, "desc": "Xe may - Nguoc chieu"},
    2: {"types": {"car", "bus"}, "desc": "O to - Nguoc chieu"},
    3: {"types": {"car", "bus"}, "desc": "O to - Cung chieu"},
    4: {"types": {"motorbike"}, "desc": "Xe may - Cung chieu"},
}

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


def line_x_at_y(top_x: float, bottom_x: float, y: int, h: int) -> float:
    """Nội suy toạ độ x của một đường chia làn phối cảnh tại độ cao y.
    Đường thu hẹp dần về phía trên (y=0) và mở rộng dần về phía dưới (y=h)."""
    t = y / h
    return top_x + (bottom_x - top_x) * t


def get_lane_perspective(center_x: int, center_y: int, top_xs: list, bottom_xs: list, h: int) -> int:
    """Xác định số làn của 1 điểm (center_x, center_y) dựa theo các đường chia làn phối cảnh.
    top_xs/bottom_xs: toạ độ x của từng đường chia tại y=0 và y=h (đã sort tăng dần)."""
    lane_num = 1
    for top_x, bottom_x in zip(top_xs, bottom_xs):
        boundary_x = line_x_at_y(top_x, bottom_x, center_y, h)
        if center_x > boundary_x:
            lane_num += 1
        else:
            break
    return lane_num


def draw_lane_lines(frame, top_xs: list, bottom_xs: list):
    """Vẽ các đường chia làn (đường giữa thẳng đứng, 2 đường ngoài xiên phối cảnh) và nhãn làn."""
    h, w = frame.shape[:2]
    num_lanes = len(top_xs) + 1

    # Vẽ từng đường chia làn (màu đỏ)
    for top_x, bottom_x in zip(top_xs, bottom_xs):
        cv2.line(frame, (int(top_x), 0), (int(bottom_x), h), (0, 0, 255), 2)

    # Nhãn tên làn: đặt tại độ cao label_y, giữa 2 đường biên tại độ cao đó
    label_y = 40
    boundaries = [line_x_at_y(t, b, label_y, h) for t, b in zip(top_xs, bottom_xs)]
    edges = [0.0] + boundaries + [float(w)]
    for i in range(num_lanes):
        lane_num = i + 1
        cx = int((edges[i] + edges[i + 1]) / 2)
        info = LANE_INFO.get(lane_num)
        cv2.putText(frame, f"Lane {lane_num}", (cx - 35, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        if info:
            cv2.putText(frame, info["desc"], (cx - 55, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)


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
def run(video_path: str, model_path: str,
        left_top: float, left_bottom: float,
        mid_x: float,
        right_top: float, right_bottom: float,
        save: bool):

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

    # 3 đường chia làn: trái (xiên), giữa (thẳng đứng), phải (xiên)
    top_ratios = [left_top, mid_x, right_top]
    bottom_ratios = [left_bottom, mid_x, right_bottom]
    top_xs = [r * w for r in top_ratios]
    bottom_xs = [r * w for r in bottom_ratios]

    print(f"[INFO] Video: {w}x{h} @ {orig_fps:.1f}fps  |  4 làn cố định (xem LANE_INFO)")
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
        draw_lane_lines(frame, top_xs, bottom_xs)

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

            # Tâm xe → xác định làn theo đường phối cảnh
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            lane_num = get_lane_perspective(center_x, center_y, top_xs, bottom_xs, h)
            lane_text = f"Lane {lane_num}"

            # Sai làn = loại xe không khớp loại xe quy định của lane đang đứng
            allowed_types = LANE_INFO.get(lane_num, {}).get("types", set())
            is_wrong = cls_name not in allowed_types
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
    parser.add_argument("--video",  default="traffic.mp4",  help="Đường dẫn video (mặc định: traffic.mp4)")
    parser.add_argument("--model",  default=None,           help="Đường dẫn file best.pt (tự tìm nếu để trống)")
    parser.add_argument("--save",   action="store_true",    help="Lưu kết quả ra output_detected.mp4")
    parser.add_argument("--left-top",     type=float, default=0.46, help="Đường trái, toạ độ x (0-1) tại ĐỈNH khung hình")
    parser.add_argument("--left-bottom",  type=float, default=0.12, help="Đường trái, toạ độ x (0-1) tại ĐÁY khung hình")
    parser.add_argument("--mid-x",        type=float, default=0.50, help="Đường giữa, toạ độ x (0-1), thẳng đứng (ranh giới 2 chiều xe)")
    parser.add_argument("--right-top",    type=float, default=0.54, help="Đường phải, toạ độ x (0-1) tại ĐỈNH khung hình")
    parser.add_argument("--right-bottom", type=float, default=0.90, help="Đường phải, toạ độ x (0-1) tại ĐÁY khung hình")
    args = parser.parse_args()

    # Tìm model
    model_path = args.model or find_model()
    if model_path is None:
        print("[ERROR] Không tìm thấy file best.pt. Hãy chỉ định --model path/to/best.pt")
        return

    run(
        video_path=args.video,
        model_path=model_path,
        left_top=args.left_top, left_bottom=args.left_bottom,
        mid_x=args.mid_x,
        right_top=args.right_top, right_bottom=args.right_bottom,
        save=args.save,
    )


if __name__ == "__main__":
    main()
