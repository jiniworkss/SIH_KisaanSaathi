from ultralytics import YOLO

def main():
    # Load YOLOv8 classification model
    model = YOLO("yolov8n-cls.pt")

    # Train on dataset
    model.train(
        data=r"H:\SIH\NEW\potato\dataset",
        epochs=200,
        imgsz=128,
        batch=8,
        workers=0   # <-- also helps on Windows
    )

if __name__ == "__main__":
    main()
