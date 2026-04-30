import torch
import torchvision.transforms as T
import numpy as np
import cv2
import torch.nn.functional as F
from PIL import Image  # Better for consistency with Colab

from model_architecture import CrowdSwinTransformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Model
model = CrowdSwinTransformer().to(device)
model.load_state_dict(
    torch.load("transformer_perfect_heatmap.pth", map_location=device)
)
model.eval()

# Transformation (Must match Colab exactly)
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_tiled_count(img_pil):
    """Replicates the Colab Tiling logic for high density"""
    w, h = img_pil.size
    mid_x, mid_y = w // 2, h // 2
    
    # Define 4 quadrants
    tiles = [
        img_pil.crop((0, 0, mid_x, mid_y)),
        img_pil.crop((mid_x, 0, w, mid_y)),
        img_pil.crop((0, mid_y, mid_x, h)),
        img_pil.crop((mid_x, mid_y, w, h))
    ]
    
    tiled_sum = 0
    for tile in tiles:
        tile_tensor = transform(tile).unsqueeze(0).to(device)
        with torch.no_grad():
            density, _ = model(tile_tensor)
            tiled_sum += torch.sum(density).item()
    return tiled_sum

def predict_image(path):
    # Load using PIL to match Colab's preprocessing behavior
    img_pil = Image.open(path).convert('RGB')
    
    # 1. Base Prediction (Whole Image)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        density_map, _ = model(img_tensor)
        base_sum = torch.sum(density_map).item()

    # 2. APPLY THE HEALTHY HYBRID SWITCH (The Colab Calibration)
    if base_sum > 1.2:
        # High Density: Apply Tiling
        raw_tiled_sum = get_tiled_count(img_pil)
        
        if raw_tiled_sum > 2000:
            final_count = int(raw_tiled_sum * 0.75) # Stadium Mode
        else:
            final_count = int(raw_tiled_sum * 0.03) # Group Mode
    else:
        # Sparse Mode
        final_count = int(base_sum * 10)

    # 3. HEATMAP VISUALIZATION
    # Convert PIL to CV2 for the heatmap overlay
    frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    h, w, _ = frame.shape
    
    # Upscale heatmap to original image size
    d_map_up = F.interpolate(density_map, size=(h, w), mode='bilinear')
    d_np = d_map_up.squeeze().cpu().numpy()
    
    # Normalize and colorize
    heat = cv2.normalize(d_np, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    
    # Overlay
    result = cv2.addWeighted(frame, 0.6, heat, 0.4, 0)
    
    output_path = "static/output.jpg"
    cv2.imwrite(output_path, result)

    return final_count, output_path