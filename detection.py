import torch
import cv2
import torch.nn.functional as F
from ultralytics import YOLO
from transformers import ViTForImageClassification, ViTImageProcessor

# ================= CONFIGURATION =================
YOLO_MODEL_PATH = r'runs\detect\yoloV12\weights\best.pt'
VIT_MODEL_PATH = 'helmet_vit_model.pth'
VIDEO_SOURCE = 'Right_short_test.mp4'
LABELS = ["no_helmet", "helmet"]
CONF = 0.5
# =================================================

def run_realtime_pipeline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Models
    yolo_model = YOLO(YOLO_MODEL_PATH)
    
    # Identify the index for 'helmet' dynamically from your LABELS list
    try:
        helmet_idx = LABELS.index("helmet")
    except ValueError:
        print("Error: 'helmet' not found in LABELS list.")
        return

    id2label = {i: label for i, label in enumerate(LABELS)}
    vit_model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224-in21k",
        num_labels=len(LABELS),
        id2label=id2label,
        label2id={label: i for i, label in enumerate(LABELS)}
    )
    vit_model.load_state_dict(torch.load(VIT_MODEL_PATH, map_location=device))
    vit_model.to(device).eval()

    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")

    # 2. Video Capture
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Detection with low threshold to ensure all candidates are passed to ViT
        results = yolo_model(frame, stream=True, verbose=False, conf=CONF)

        for r in results:
            for box_data in r.boxes:
                # Bounding Box Coordinates
                x1, y1, x2, y2 = map(int, box_data.xyxy[0].cpu().numpy())
                
                # Image Slicing (Memory Buffer)
                crop_bgr = frame[max(0, y1):y2, max(0, x1):x2]
                if crop_bgr.size == 0:
                    continue

                # ViT Inference
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                inputs = processor(images=crop_rgb, return_tensors="pt").to(device)
                
                with torch.no_grad():
                    outputs = vit_model(**inputs)
                    # Convert raw logits to probabilities
                    probs = F.softmax(outputs.logits, dim=-1)
                    
                    # Target the specific 'helmet' index
                    helmet_prob = probs[0][helmet_idx].item()

                # --- UNCONDITIONAL DRAWING ---
                display_text = f"helmet {helmet_prob:.2f}"
                
                # Static Green Color
                box_color = (0, 255, 0)
                
                # Draw Box
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                
                # Draw Label
                cv2.putText(frame, display_text, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        cv2.imshow('Helmet Metrics (Fixed Green)', frame)
        
        # Exit logic
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_realtime_pipeline()