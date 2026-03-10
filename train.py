# train.py
import os
import time
import torch
import torch_directml
from torch.utils.data import DataLoader
from torch import optim

# Custom modules
from models.detr import build_detr
from utils.dataset import ITDAVDataset
from utils.matcher import HungarianMatcher
from utils.loss import SetCriterion

def collate_fn(batch):
    return tuple(zip(*batch))

def train_one_epoch(model, criterion, data_loader, optimizer, device):
    model.train()
    criterion.train()
    epoch_loss = 0
    total_batches = len(data_loader)
    
    for i, (images, targets) in enumerate(data_loader):
        images = torch.stack(images).to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(images)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        optimizer.zero_grad()
        losses.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        epoch_loss += losses.item()
        
        # Print an update every 50 batches so your friend knows it isn't frozen
        if i % 50 == 0:
            print(f"   -> Batch {i}/{total_batches} | Loss: {losses.item():.4f}")
            
    return epoch_loss / total_batches

def main():
    device = torch_directml.device()
    print(f"Using: {torch_directml.device_name(torch_directml.default_device())}")
    os.makedirs('weights', exist_ok=True)

    #Build Model
    model = build_detr(num_classes=9, num_queries=100).to(device)
    
    # --- RESUME LOGIC ---
    checkpoint_path = "weights/detr_itdav_last.pth"
    start_epoch = 1
    if os.path.exists(checkpoint_path):
        print(f"Found existing parameters at {checkpoint_path}. Loading...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from Epoch {start_epoch}")

    #Setup Loss/Data
    matcher = HungarianMatcher(cost_class=1, cost_bbox=5, cost_giou=2)
    criterion = SetCriterion(num_classes=9, matcher=matcher, weight_dict={'loss_ce': 1, 'loss_bbox': 5, 'loss_giou': 2})
    criterion.to(device)

    train_dataset = ITDAVDataset(img_dir='ITDAV-25/train/images', label_dir='ITDAV-25/train/labels')
    data_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0, collate_fn=collate_fn)

    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    
    #Training Loop
    total_epochs = 20 
    for epoch in range(start_epoch, total_epochs + 1):
        print(f"\n--- Epoch {epoch}/{total_epochs} ---")
        avg_loss = train_one_epoch(model, criterion, data_loader, optimizer, device)
        
        # SAVE PARAMETERS AFTER EVERY EPOCH
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, checkpoint_path)
        print(f"Loss: {avg_loss:.4f} | Parameters saved to {checkpoint_path}")

    # FINAL SAVED PARAMETERS FILE
    final_file = "weights/detr_itdav_final_20ep.pth"
    torch.save(model.state_dict(), final_file)
    print(f"\nTraining Complete. Final parameters file generated: {final_file}")

if __name__ == "__main__":
    main()