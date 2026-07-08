import os
import glob
import json
import cv2
import torch
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

try:
    from facenet_pytorch import MTCNN
except ImportError:
    print("[Error] facenet-pytorch is required for face detection. Please run:")
    print("pip install facenet-pytorch")
    exit()

# GPU Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[System] Using device for preprocessing: {device}")

# Speed-optimized MTCNN: min_face_size=80 reduces scale-space search space
detector = MTCNN(keep_all=False, select_largest=True, min_face_size=80, post_process=False, device=device)

def crop_and_align_face_first_frame(frame):
    """Detects and crops face, returning the bounding box coordinates for reuse."""
    pil_img = Image.fromarray(frame)
    try:
        boxes, _, landmarks = detector.detect(pil_img, landmarks=True)
    except Exception:
        boxes, landmarks = None, None

    if boxes is not None and len(boxes) > 0 and landmarks is not None and len(landmarks) > 0:
        box = boxes[0]          # (x1, y1, x2, y2)
        nose = landmarks[0][2]  # Nose tip
        
        w, h = box[2] - box[0], box[3] - box[1]
        size = int(1.25 * max(w, h))
        
        x_center, y_center = int(nose[0]), int(nose[1])
        x1 = max(0, x_center - size // 2)
        y1 = max(0, y_center - size // 2)
        x2 = min(frame.shape[1], x_center + size // 2)
        y2 = min(frame.shape[0], y_center + size // 2)
        
        return frame[y1:y2, x1:x2], (x1, y1, x2, y2)
    return None, None

def crop_with_existing_box(frame, box):
    """Crops a frame using pre-computed bounding box coordinates (Very Fast)."""
    if box is None:
        h, w, _ = frame.shape
        min_dim = min(h, w)
        y1, x1 = (h - min_dim) // 2, (w - min_dim) // 2
        return frame[y1:y1+min_dim, x1:x1+min_dim]
        
    x1, y1, x2, y2 = box
    cropped = frame[y1:y2, x1:x2]
    if cropped.size == 0:
        h, w, _ = frame.shape
        min_dim = min(h, w)
        y1, x1 = (h - min_dim) // 2, (w - min_dim) // 2
        return frame[y1:y1+min_dim, x1:x1+min_dim]
    return cropped

def preprocess_video_file(video_path, output_dir, T=6, target_size=300):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        return False

    step = max(1, total_frames // T)
    frames = []
    
    for i in range(T):
        frame_idx = i * step
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        
    cap.release()

    if len(frames) == 0:
        return False

    while len(frames) < T:
        frames.append(frames[-1])

    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Run MTCNN face detection on Frame 0 only (Saves 83% of detection time!)
    first_frame_cropped, saved_box = crop_and_align_face_first_frame(frames[0])
    
    # 2. Crop all frames using cached coordinates
    for idx, frame in enumerate(frames):
        if idx == 0 and first_frame_cropped is not None:
            cropped = first_frame_cropped
        else:
            cropped = crop_with_existing_box(frame, saved_box)
            
        # Resize to 300x300
        resized = cv2.resize(cropped, (target_size, target_size))
        # Save as JPEG (convert back to BGR)
        cv2.imwrite(os.path.join(output_dir, f"frame_{idx}.jpg"), cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
        
    return True

def process_single_video_task(args):
    video_path, output_dir, T, idx, total, label = args
    success = preprocess_video_file(video_path, output_dir, T=T)
    if success:
        print(f"[{idx}/{total}] Processed {label.upper()}: {os.path.basename(video_path)}")
    else:
        print(f"[{idx}/{total}] ❌ Failed: {os.path.basename(video_path)}")

def preprocess_by_folders_threaded(input_dir, output_dir, T=6, max_workers=8):
    categories = ["real", "fake"]
    tasks = []
    
    # Gather tasks
    for category in categories:
        cat_input_dir = os.path.join(input_dir, category)
        if not os.path.exists(cat_input_dir):
            continue
            
        video_files = []
        for ext in ["*.mp4", "*.avi", "*.mov", "*.mkv"]:
            video_files.extend(glob.glob(os.path.join(cat_input_dir, ext)))
            
        for video_path in video_files:
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            video_out_dir = os.path.join(output_dir, category, f"video_{video_name}")
            tasks.append((video_path, video_out_dir, T, category))

    total_tasks = len(tasks)
    if total_tasks == 0:
        return False
        
    print(f"[Processing] Found {total_tasks} videos total. Running threaded face-cropper using {max_workers} threads...")
    
    # Pack tasks with index and total for progress logging
    final_tasks = []
    for idx, task in enumerate(tasks):
        video_path, video_out_dir, T_val, label = task
        final_tasks.append((video_path, video_out_dir, T_val, idx + 1, total_tasks, label))
        
    # Execute in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        executor.map(process_single_video_task, final_tasks)
        
    return True

def main():
    input_dir = "raw_videos"
    output_dir = "processed_dataset"
    T = 6
    
    # Set to number of CPU cores on HP Victus (typically 8 threads)
    max_workers = 8 
    
    print("==================================================")
    print("ISTVT High-Speed Parallel Preprocessing Tool")
    print("==================================================")
    
    success = preprocess_by_folders_threaded(input_dir, output_dir, T=T, max_workers=max_workers)
        
    if success:
        print(f"\n[System] Preprocessing complete! Output saved to '{output_dir}/'")
    else:
        print("\n[Notice] No videos processed. Ensure raw videos are inside 'raw_videos/real' and 'raw_videos/fake'")

if __name__ == "__main__":
    main()