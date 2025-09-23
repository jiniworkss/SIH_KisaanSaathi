from ultralytics import YOLO
import os

# Load trained model
model = YOLO("H:/SIH/NEW/potato/runs/classify/train/weights/best.pt")

# Folder containing test images
test_folder = "H:/SIH/NEW/potato/test_images"
# Folder to save predictions
save_folder = "H:/SIH/NEW/potato/predictions"
os.makedirs(save_folder, exist_ok=True)

# Class names (match your dataset folder names)
class_names = ["healthy", "diseased"]

# Loop through images
for img_name in os.listdir(test_folder):
    if img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(test_folder, img_name)
        
        # Run prediction
        results = model(img_path)
        
        # Show result
        results[0].show()
        
        # Get top prediction
        pred_index = results[0].probs.top1
        pred_conf = results[0].probs.top1conf.item()  # convert tensor to float
        pred_class = class_names[pred_index]
        
        print(f"Image: {img_name}")
        print(f"Predicted class: {pred_class}, Confidence: {pred_conf:.2f}")
        
        # Save image with prediction
        results[0].save(save_folder)