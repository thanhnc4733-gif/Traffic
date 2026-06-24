from ultralytics import YOLO
import cv2

# Load model
model = YOLO(
    r"D:\trafficProject\runs\detect\run\vehicle_detection-3\weights\best.pt"
)

# Đọc video
cap = cv2.VideoCapture("traffic.mp4")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Nhận diện
    results = model(frame)

    # Vẽ kết quả YOLO
    annotated_frame = results[0].plot()

    # Kích thước video
    h, w = frame.shape[:2]

    # Chia 3 làn
    lane1 = w // 3
    lane2 = (w // 3) * 2

    # Vẽ vạch làn
    cv2.line(annotated_frame, (lane1, 0), (lane1, h), (0, 255, 0), 3)
    cv2.line(annotated_frame, (lane2, 0), (lane2, h), (0, 255, 0), 3)

    # Duyệt từng xe
    for box in results[0].boxes:

        x1, y1, x2, y2 = box.xyxy[0]

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        # Tâm xe
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        # Vẽ tâm
        cv2.circle(
            annotated_frame,
            (center_x, center_y),
            5,
            (0, 0, 255),
            -1
        )

        # Xác định làn
        if center_x < lane1:
            lane_text = "Lane 1"

        elif center_x < lane2:
            lane_text = "Lane 2"

        else:
            lane_text = "Lane 3"

        # Hiển thị làn
        cv2.putText(
            annotated_frame,
            lane_text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    cv2.imshow("Vehicle Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()