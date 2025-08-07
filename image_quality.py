import numpy as np
import cv2
import os
# from tabulate import tabulate
import matplotlib.pyplot as plt
from PIL import Image
import io
def estimate_noise_level(image):
    """Estimate noise level in a grayscale image based on pixel variance."""
    return np.var(image)

def estimate_edge_strength(image):
    """Estimate edge strength using Sobel operator."""
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobelx**2 + sobely**2)
    return np.mean(edge_magnitude)

def estimate_contrast(image):
    """Estimate image contrast using standard deviation of pixel intensities."""
    return np.std(image)
def assess_image_quality(img, img_name, output_dir=None):
    # Handle different input types
    if isinstance(img, str):
        # If img is a file path
        pil_img = Image.open(img).convert("RGB")
    elif hasattr(img, 'read'):
        # If img is a file-like object (uploaded file)
        pil_img = Image.open(img).convert("RGB")
    else:
        # If img is already a PIL Image
        pil_img = img.convert("RGB")
    
    # Convert PIL image to OpenCV format
    img_array = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Convert to grayscale and compute initial metrics
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    noise_level = estimate_noise_level(gray)
    edge_strength = estimate_edge_strength(gray)
    contrast = estimate_contrast(gray)
    
    # Adaptive denoising based on noise level
    if noise_level > 5000:  # Extreme noise
        denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=100, sigmaSpace=75)
        denoised = cv2.fastNlMeansDenoising(denoised, h=30, templateWindowSize=7, searchWindowSize=21)
        denoised = cv2.medianBlur(denoised, 5)
        denoised = cv2.GaussianBlur(denoised, (3, 3), sigmaX=0.5)
    elif noise_level > 2500:  # Heavy noise
        denoised = cv2.fastNlMeansDenoising(gray, h=20, templateWindowSize=7, searchWindowSize=21)
        denoised = cv2.medianBlur(denoised, 3)
    elif noise_level > 1000:  # Moderate noise
        denoised = cv2.fastNlMeansDenoising(gray, h=8, templateWindowSize=7, searchWindowSize=21)
    else:  # Slight/no noise
        denoised = cv2.medianBlur(gray, 3)
    
    # Apply CLAHE with adaptive clip limit
    clip_limit = 2.0 if contrast > 50 else 3.0
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    # Save intermediate images if output directory is provided
    if output_dir:
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        cv2.imwrite(os.path.join(output_dir, f"gray_{img_name}.png"), gray)
        cv2.imwrite(os.path.join(output_dir, f"denoised_{img_name}.png"), denoised)
        cv2.imwrite(os.path.join(output_dir, f"enhanced_{img_name}.png"), enhanced)
    
    # Resolution
    height, width = gray.shape
    resolution = width * height
    
    # Sharpness (Laplacian variance on enhanced image)
    laplacian = cv2.Laplacian(enhanced, cv2.CV_64F)
    sharpness = laplacian.var()
    
    # Contrast (standard deviation of enhanced image)
    contrast = enhanced.std()
    
    # Noise (standard deviation of residuals after smoothing)
    smoothed = cv2.GaussianBlur(enhanced, (5, 5), 0)
    noise = np.std(enhanced - smoothed)
    
    # Brightness (mean pixel intensity)
    brightness = enhanced.mean()
    
    # Edge detection (Canny + Sobel + Laplacian)
    canny_low = 20 if edge_strength < 5 else (30 if edge_strength < 10 else (80 if edge_strength > 50 else 60))
    canny_high = 40 if edge_strength < 5 else (60 if edge_strength < 10 else (110 if edge_strength > 50 else 90))
    edges = cv2.Canny(enhanced, canny_low, canny_high)
    sobelx = cv2.Sobel(enhanced, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(enhanced, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.convertScaleAbs(np.hypot(sobelx, sobely))
    _, sobel_binary = cv2.threshold(sobel, 15 if edge_strength < 5 else 20, 255, cv2.THRESH_BINARY)
    laplacian = cv2.Laplacian(enhanced, cv2.CV_64F)
    laplacian = cv2.convertScaleAbs(laplacian)
    _, laplacian_binary = cv2.threshold(laplacian, 10, 255, cv2.THRESH_BINARY)
    combined_edges = cv2.bitwise_or(sobel_binary, laplacian_binary)
    final_edges = cv2.bitwise_or(edges, combined_edges)
    
    # Light dilation to connect edge fragments
    kernel = np.ones((3, 3), np.uint8)
    final_edges = cv2.dilate(final_edges, kernel, iterations=1)
    
    # Edge density
    edge_density = np.sum(final_edges > 0) / resolution
    
    # Save edge image if output directory is provided
    if output_dir:
        edge_filename = os.path.join(output_dir, f"edges_{img_name}.png")
        cv2.imwrite(edge_filename, final_edges)
    
    return {
        "Image": img_name,
        "Resolution": f"{width}x{height}",
        "Pixels": resolution,
        "Sharpness": round(sharpness, 2),
        "Contrast": round(contrast, 2),
        "Noise": round(noise, 2),
        "Brightness": round(brightness, 2),
        "Edge Density": round(edge_density, 4),
        "Images": {
            "grayscale": gray,
            "denoised": denoised,
            "enhanced": enhanced,
            "edges": final_edges
        }
    }
def visualize_edges(img_data, image_name):
    """
    Visualize the original, denoised, enhanced, and edge images.
    """
    fig, axes = plt.subplots(1, 4, figsize=(15, 5))
    axes[0].imshow(img_data["Images"]["grayscale"], cmap='gray')
    axes[0].set_title(f"Original: {image_name}")
    axes[0].axis('off')
    axes[1].imshow(img_data["Images"]["denoised"], cmap='gray')
    axes[1].set_title("Denoised")
    axes[1].axis('off')
    axes[2].imshow(img_data["Images"]["enhanced"], cmap='gray')
    axes[2].set_title("CLAHE Enhanced")
    axes[2].axis('off')
    axes[3].imshow(img_data["Images"]["edges"], cmap='gray')
    axes[3].set_title("Edges (Canny+Sobel+Laplacian)")
    axes[3].axis('off')
    plt.tight_layout()
    
    # Save plot to bytes for Streamlit display
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return buf