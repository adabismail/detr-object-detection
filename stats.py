import torch
import os
from PIL import Image
import numpy as np
from collections import defaultdict

# Project-Specific Import (Only needs your models folder)
from models.detr import build_detr

# ITDAV-25 Classes
CLASSES = [
    'Person', 'Rider', 'Bicycle', 'Motorcycle', 'Car', 
    'Bus', 'Stray Animal', 'Heavy Vehicle', 'Electric Rickshaw'
]

@torch.no_grad()
def get_prediction_stats():
    # Locked to CPU so your laptop doesn't crash
    device = torch.device('cpu')
    
    print("Building DETR model...")
    model = build_detr(num_classes=9, num_queries=100)
    model.to(device)
    
    weights_path = r'weights\detr_itdav_final_20ep.pth'
    if not os.path.exists(weights_path):
        print(f"Error: Missing {weights_path}")
        return

    print(f"Loading 20-epoch brain...")
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()

    # Pointing to your actual test images
    test_dir = r'ITDAV-25\test\images'
    if not os.path.exists(test_dir):
        print(f"Error: Could not find {test_dir}. Check your path!")
        return

    image_files = [f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    image_files = image_files[:100]  # This chops the list down to exactly 100 images
    if not image_files:
        print("No images found in the test directory.")
        return

    print(f"Found {len(image_files)} images. Running analysis at 0.15 threshold...\n")

    # Trackers for our metrics
    class_counts = defaultdict(int)
    class_confidences = defaultdict(list)
    total_images_with_detections = 0

    for idx, img_name in enumerate(image_files):
        img_path = os.path.join(test_dir, img_name)
        
        orig_image = Image.open(img_path).convert("RGB")
        image = orig_image.resize((640, 480))
        img_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()
        img_tensor = img_tensor.unsqueeze(0).to(device) / 255.0

        outputs = model(img_tensor)
        
        probas = outputs['pred_logits'].softmax(-1)[0, :, :-1]
        scores, labels = probas.max(-1)
        
        # The 0.15 threshold you requested earlier
        keep = scores > 0.15
        
        if keep.any():
            total_images_with_detections += 1
            valid_scores = scores[keep]
            valid_labels = labels[keep]
            
            for score, label in zip(valid_scores, valid_labels):
                class_name = CLASSES[label.item()]
                class_counts[class_name] += 1
                class_confidences[class_name].append(score.item())
        
        # Progress update so you know it hasn't frozen
        if (idx + 1) % 10 == 0 or (idx + 1) == len(image_files):
            print(f"Processed {idx + 1}/{len(image_files)} images...")

    # Print Final Report
    print("\n" + "="*50)
    print(" PREDICTION STATS REPORT (20 Epochs @ 0.15 Thresh)")
    print("="*50)
    print(f"Total Images Analyzed: {len(image_files)}")
    print(f"Images with at least 1 detection: {total_images_with_detections}")
    print("-" * 50)
    
    print(f"{'Class Name':<20} | {'Total Found':<12} | {'Avg Confidence'}")
    print("-" * 50)
    
    for class_name in CLASSES:
        count = class_counts[class_name]
        if count > 0:
            avg_conf = np.mean(class_confidences[class_name]) * 100
            print(f"{class_name:<20} | {count:<12} | {avg_conf:.1f}%")
        else:
            print(f"{class_name:<20} | {0:<12} | 0.0% (BLIND SPOT)")
    print("="*50)

if __name__ == "__main__":
    get_prediction_stats()