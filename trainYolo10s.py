from ultralytics import YOLO
import torch

def main():
    # Load a pretrained YOLOv10s model
    model = YOLO('yolov10s.pt') 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Train the model
    results = model.train(
        data='Motorcycle_both_camera_(left_and_right)-11/data.yaml',
        name="yoloV10",
        epochs=100,
        imgsz=640,
        batch=8,
        hsv_s=0.25, hsv_v=0.1,
        device=device,
    )

    # The results object contains training metrics
    print(f"Training completed. Best model saved at: {results.save_dir}")

if __name__ == '__main__':
    main()