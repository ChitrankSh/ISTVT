import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from model import ISTVT
from dataset import DeepfakeSequenceDataset
from visualize import LRPVisualizer

def evaluate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for videos, labels in val_loader:
            videos, labels = videos.to(device), labels.to(device)
            logits = model(videos)
            loss = criterion(logits, labels)
            val_loss += loss.item()
            
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
    avg_loss = val_loss / len(val_loader)
    accuracy = correct / total if total > 0 else 0
    return avg_loss, accuracy

def main():
    print("==================================================")
    print("ISTVT Training & Validation Pipeline (High-Speed)")
    print("==================================================")

    # Automatically select CUDA if available (RTX 3050)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System] Using device: {device}")

    # Path to the cropped face dataset directory
    dataset_dir = "processed_dataset" 

    # Load dataset
    print("[System] Loading processed dataset...")
    dataset = DeepfakeSequenceDataset(root_dir=dataset_dir, T=6, target_size=300)

    # Train/Val Split (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    # HIGH-SPEED OPTIMIZATION: 
    # - batch_size = 8 balances maximum speed and fits comfortably inside RTX 3050 VRAM.
    # - num_workers = 4 parallelizes data loading to bypass OneDrive / disk read bottle-necks.
    # - pin_memory = True speeds up data transfers from CPU host to GPU device.
    train_loader = DataLoader(
        train_set, 
        batch_size=8, 
        shuffle=True, 
        drop_last=True, 
        num_workers=4, 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_set, 
        batch_size=8, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )

    # Initialize Model (4 blocks, 10x10 patch shape)
    print("[System] Initializing ISTVT Model...")
    model = ISTVT(num_blocks=4, dim=728, num_heads=8, sequence_length=6, patch_size=10).to(device)

    # Training configuration
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0005, momentum=0.9)
    criterion = nn.BCEWithLogitsLoss()

    best_acc = 0.0
    num_epochs = 1  # Set to 5 epochs for 30-min training, change to 1 for quick test run

    print(f"\n--- Starting Training ({num_epochs} Epochs) ---")
    for epoch in range(num_epochs):
        model.train()
        loss_epoch = 0
        for step, (videos, labels) in enumerate(train_loader):
            videos, labels = videos.to(device), labels.to(device)
            
            optimizer.zero_grad()
            logits = model(videos)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            loss_epoch += loss.item()
            
            # Periodically clear CUDA cache to prevent VRAM spikes
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                
            # Print status every 10 steps to prevent terminal clutter
            if (step + 1) % 10 == 0 or (step + 1) == len(train_loader):
                print(f"Epoch [{epoch+1}/{num_epochs}] | Step [{step+1}/{len(train_loader)}] | Loss: {loss.item():.4f}")
            
        avg_train_loss = loss_epoch / len(train_loader)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        print(f"--> Epoch {epoch+1} Summary: Train Loss = {avg_train_loss:.4f} | Val Loss = {val_loss:.4f} | Val Accuracy = {val_acc*100:.2f}%")
        
        # Save model checkpoint if validation accuracy increases
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print(f"[Model Saved] New best validation accuracy: {best_acc*100:.2f}%")

    print("\n--- Training Finished! Loading Best Model for Visualization ---")
    if os.path.exists("best_model.pth"):
        model.load_state_dict(torch.load("best_model.pth"))
        
    model.eval()
    test_video, test_label = val_set[0]
    test_video = test_video.unsqueeze(0)  # Add batch dimension

    visualizer = LRPVisualizer(model, device=device)
    pred_prob, heatmap_t, heatmap_s = visualizer.generate_heatmaps(test_video)
    
    output_image = "lrp_explanation.png"
    visualizer.save_visualization(test_video, heatmap_t, heatmap_s, pred_prob, save_path=output_image)

    print("\n" + "="*50)
    print(f"🎉 Pipeline completed successfully!")
    print(f"Best Model Saved as: 'best_model.pth'")
    print(f"Best Validation Accuracy: {best_acc*100:.2f}%")
    print(f"Heatmap Overlay saved to: '{output_image}'")
    print("="*50)

if __name__ == "__main__":
    main()