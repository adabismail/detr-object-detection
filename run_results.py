# run_results.py
import torch
import cv2
import numpy as np
from PIL import Image
import os
from models.detr import build_detr
from utils.box_ops import box_cxcywh_to_xyxy

CLASSES = ['Person', 'Rider', 'Bicycle', 'Motorcycle', 'Car', 'Bus', 'Stray Animal', 'Heavy Vehicle', 'Electric Rickshaw']

def run_on_laptop(image_path, model_path):
    print(f"Loading model on CPU from {model_path}...")
    model = build_detr(num_classes=9, num_queries=100)
    
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    print(f"Processing image: {image_path}")
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    img_tensor = torch.from_numpy(np.array(img.resize((640, 480)))).permute(2, 0, 1).float()
    img_tensor = img_tensor.unsqueeze(0) / 255.0

    with torch.no_grad():
        outputs = model(img_tensor)

    probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
    keep = probas.max(-1).values > 0.2
    
    bboxes = box_cxcywh_to_xyxy(outputs['pred_boxes'][0, keep])
    bboxes = bboxes * torch.tensor([w, h, w, h])

    cv_img = cv2.imread(image_path)
    for p, (xmin, ymin, xmax, ymax) in zip(probas[keep], bboxes.tolist()):
        cl = p.argmax()
        cv2.rectangle(cv_img, (int(xmin), int(ymin)), (int(xmax), int(ymax)), (0, 255, 0), 2)
        cv2.putText(cv_img, f"{CLASSES[cl]}", (int(xmin), int(ymin)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    cv2.imshow("Thermal Detections", cv_img)
    cv2.waitKey(0)


if __name__ == "__main__":
    # Change 'test_image.jpg' to a real image name inside your ITDAV-25/test/images folder
    target_image = 'ITDAV-25/test/images/img_14256.jpg'
    # weights_file = 'C:\Users\SAMSUNG\OneDrive\ドキュメント\detr_itdav_final_20ep.pth\detr_itdav_final_20ep'
    weights_file = 'weights/detr_itdav_final_20ep.pth'
    
    if os.path.exists(target_image):
        run_on_laptop(target_image, weights_file)
    else:
        print(f"Please place an image at {target_image} to test on your laptop.")