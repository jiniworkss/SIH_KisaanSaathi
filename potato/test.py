from ultralytics import YOLO

# Load trained model
model = YOLO("H:/SIH/NEW/potato/runs/classify/train/weights/best.pt")

# Predict on a test image
results = model("H:/SIH/NEW/potato/potato3.jpeg")  # results is a list

# Show the first (and only) result
results[0].show()   # Use index 0
