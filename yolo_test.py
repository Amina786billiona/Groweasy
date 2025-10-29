from ultralytics import YOLO

# Load YOLO model
model = YOLO('yolov8n.pt')

# Detect faces in baby.jpg
results = model('data/baby.jpg')

# Show image with boxes
results[0].show()