# test.py
import torch
import torch_directml
import cv2
import os
import numpy as np
from PIL import Image
from models.detr import build_detr
from utils.box_ops import box_cxcywh_to_xyxy

# ITDAV-25 Class Map
CLASSES = [
    'Person', 'Rider', 'Bicycle', 'Motorcycle', 'Car', 
    'Bus', 'Stray Animal', 'Heavy Vehicle', 'Electric Rickshaw'
]

COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

@torch.no_grad()
def infer(model, image_path, device, threshold=0.3):
    model.eval()
    
    orig_image = Image.open(image_path).convert("RGB")
    w, h = orig_image.size
    
    image = orig_image.resize((640, 480))
    img_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
    img_tensor = img_tensor.unsqueeze(0).to(device) / 255.0

    outputs = model(img_tensor)

    probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
    keep = probas.max(-1).values > threshold

    bboxes_scaled = outputs['pred_boxes'][0, keep]
    bboxes_scaled = box_cxcywh_to_xyxy(bboxes_scaled)
    bboxes_scaled = bboxes_scaled * torch.tensor([w, h, w, h], device=device)

    return probas[keep], bboxes_scaled

def visualize(image_path, probas, bboxes, output_path):
    img = cv2.imread(image_path)
    
    for p, (xmin, ymin, xmax, ymax), in zip(probas, bboxes.tolist()):
        cl = p.argmax()
        label = f"{CLASSES[cl]}: {p[cl]:.2f}"
        color = COLORS[cl]
        
        cv2.rectangle(img, (int(xmin), int(ymin)), (int(xmax), int(ymax)), color, 2)
        cv2.putText(img, label, (int(xmin), int(ymin) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.imwrite(output_path, img)
    print(f"Saved visualization to: {output_path}")

def main():
    device = torch_directml.device()
    
    model = build_detr(num_classes=9, num_queries=100).to(device)
    
    # Match the exact filename output by train.py
    checkpoint = torch.load('weights/detr_itdav_final_20ep.pth', map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    print("Model Loaded Successfully!")

    test_dir = 'ITDAV-25/test/images'
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)

    # Ensure the folder actually exists before trying to list it
    if not os.path.exists(test_dir):
        print(f"Warning: Test directory {test_dir} not found. Create it and add images to test.")
        return

    test_images = [f for f in os.listdir(test_dir) if f.endswith('.jpg')][:10] 
    
    for img_name in test_images:
        path = os.path.join(test_dir, img_name)
        out_path = os.path.join(output_dir, f"res_{img_name}")
        
        probas, bboxes = infer(model, path, device, threshold=0.3)
        visualize(path, probas, bboxes, out_path)

if __name__ == "__main__":
    main()