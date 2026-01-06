import torch
import clip
from PIL import Image
import numpy as np
from typing import Iterable
from videorag.evidence import Frame, iter_windows

def select_key_frames_clip_batch(
    all_frames: list[Frame],
    windows: list[tuple[float, float, list[Frame]]],
    max_frames_per_window: int = 3,
) -> list[tuple[float, float, list[Frame]]]:
    """
    Pre-compute CLIP embeddings for ALL frames once, then filter windows.
    Much faster than loading CLIP model per window.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)  # Load ONCE
    
    # Pre-compute embeddings for all unique frames
    unique_frames = {f.path: f for f in all_frames}.values()
    frame_to_embedding = {}
    
    # Batch process all frames at once
    images = [preprocess(Image.open(f.path)) for f in unique_frames]
    if images:
        image_tensor = torch.stack(images).to(device)
        with torch.no_grad():
            embeddings = model.encode_image(image_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        
        for frame, emb in zip(unique_frames, embeddings):
            frame_to_embedding[frame.path] = emb.cpu()
    
    # Now filter windows using pre-computed embeddings
    filtered_windows = []
    for w_start, w_end, window_frames in windows:
        if len(window_frames) <= max_frames_per_window:
            filtered_windows.append((w_start, w_end, window_frames))
            continue
        
        # Get embeddings for this window's frames
        window_embeddings = [frame_to_embedding[f.path] for f in window_frames]
        window_embeddings = torch.stack(window_embeddings)
        
        # Select diverse frames
        selected_indices = [0]
        remaining_indices = list(range(1, len(window_frames)))
        
        while len(selected_indices) < max_frames_per_window and remaining_indices:
            selected_embs = window_embeddings[selected_indices]
            remaining_embs = window_embeddings[remaining_indices]
            
            similarities = remaining_embs @ selected_embs.T
            min_similarities = similarities.min(dim=1)[0]
            best_idx = min_similarities.argmin().item()
            
            selected_indices.append(remaining_indices[best_idx])
            remaining_indices.pop(best_idx)
        
        filtered_windows.append((w_start, w_end, [window_frames[i] for i in sorted(selected_indices)]))
    
    return filtered_windows

# Usage in iter_windows or generate_evidence
def iter_windows_with_clip(
    frames: list[Frame],
    window_seconds: float,
    stride_seconds: float,
    max_frames_per_window: int = 3,
) -> Iterable[tuple[float, float, list[Frame]]]:
    for w_start, w_end, window_frames in iter_windows(frames, window_seconds, stride_seconds):
        # Filter frames using CLIP before sending to vision model
        key_frames = select_key_frames_clip_batch(
            window_frames,
            max_frames=max_frames_per_window,
        )
        yield (w_start, w_end, key_frames)