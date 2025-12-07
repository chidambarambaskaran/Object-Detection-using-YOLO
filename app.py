from ultralytics import YOLO
import cv2

# Load YOLO model (nano version is fastest)
model = YOLO("yolov8n.pt")

# Input video file (change to your file)
video_path = "vehicles.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO prediction
    results = model(frame)

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    # Show the result in a window
    cv2.imshow("YOLO Vehicle Detection", annotated_frame)

    # Press 'q' to exit video early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
