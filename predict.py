import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torchvision import transforms

from model import DigitClassifier

# Project paths (built relative to this file so commands work from any folder).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pth")
MODEL_INFO_PATH = os.path.join(MODELS_DIR, "best_model_info.json")

# Standard MNIST grayscale pixel mean and standard deviation used during training.
IMAGE_SIZE = 28
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def load_model_info(info_path=MODEL_INFO_PATH):
    """Load saved metadata about the best-performing model."""
    with open(info_path, "r", encoding="utf-8") as info_file:
        model_info = json.load(info_file)
    return model_info


def load_best_model(model_path=BEST_MODEL_PATH, info_path=MODEL_INFO_PATH):
    """Rebuild the best ANN architecture and load its trained weights."""
    model_info = load_model_info(info_path)

    model = DigitClassifier(
        hidden_size_1=model_info["hidden_size_1"],
        hidden_size_2=model_info["hidden_size_2"],
    )

    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)

    # Switch model to evaluation mode for inference.
    model.eval()
    return model, model_info


def convert_to_grayscale(image):
    """Convert any image (including transparent PNGs) to grayscale."""
    # Transparent PNGs turn black if converted directly to "L".
    # Place them onto a solid white background first so dark strokes stay visible.
    has_transparency = image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_transparency:
        rgba_image = image.convert("RGBA")
        white_background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_background, rgba_image)
        return composited.convert("L")

    return image.convert("L")


def get_border_pixels(pixel_array):
    """Collect pixels along the four edges of the image to estimate background."""
    height, width = pixel_array.shape
    strip = max(1, min(height, width) // 20)
    top_edge = pixel_array[:strip, :].ravel()
    bottom_edge = pixel_array[-strip:, :].ravel()
    left_edge = pixel_array[:, :strip].ravel()
    right_edge = pixel_array[:, -strip:].ravel()
    return np.concatenate([top_edge, bottom_edge, left_edge, right_edge])


def remove_background_noise(grayscale_image):
    """Subtract background lighting/shadows and boost digit contrast to [0, 255]."""
    pixel_array = np.array(grayscale_image, dtype=np.float32)
    height, width = pixel_array.shape
    border_pixels = get_border_pixels(pixel_array)
    border_median = float(np.median(border_pixels))
    border_std = float(np.std(border_pixels))

    # For uneven lighting (e.g., photographed paper with shadows), subtract a
    # smooth blurred copy of the image to remove the changing background level.
    if border_std > 12.0:
        blur_radius = max(10, min(height, width) // 8)
        blurred_bg = np.array(
            grayscale_image.filter(ImageFilter.GaussianBlur(radius=blur_radius)),
            dtype=np.float32,
        )
        cleaned = np.clip(pixel_array - blurred_bg, 0, 255)
        noise_threshold = 70.0
    else:
        # For uniform backgrounds, subtract the border brightness directly.
        cleaned = np.clip(pixel_array - border_median, 0, 255)
        noise_threshold = 45.0

    max_brightness = cleaned.max()
    if max_brightness <= 0:
        return np.zeros_like(pixel_array)

    # Stretch contrast to [0, 255] so dim drawings become crisp and bright.
    cleaned = cleaned * (255.0 / max_brightness)
    cleaned[cleaned < noise_threshold] = 0
    return cleaned


def remove_small_specks(pixel_array):
    """Remove tiny stray marks (like corner dust or watermarks) before cropping."""
    height, width = pixel_array.shape
    mask_size = 64

    # Slightly dilate the binary mask before shrinking so ultra-thin lines stay connected.
    binary_mask = Image.fromarray((pixel_array > 0).astype(np.uint8) * 255)
    binary_mask = binary_mask.filter(ImageFilter.MaxFilter(size=3))
    small_mask = np.array(
        binary_mask.resize((mask_size, mask_size), Image.Resampling.BILINEAR)
    ) > 15

    visited = np.zeros((mask_size, mask_size), dtype=bool)
    components = []

    # Group connected bright pixels using simple breadth-first search (BFS).
    for start_y in range(mask_size):
        for start_x in range(mask_size):
            if not small_mask[start_y, start_x] or visited[start_y, start_x]:
                continue

            queue = [(start_y, start_x)]
            visited[start_y, start_x] = True
            region_pixels = []

            while len(queue) > 0:
                curr_y, curr_x = queue.pop()
                region_pixels.append((curr_y, curr_x))
                for step_y in (-1, 0, 1):
                    for step_x in (-1, 0, 1):
                        next_y = curr_y + step_y
                        next_x = curr_x + step_x
                        if 0 <= next_y < mask_size and 0 <= next_x < mask_size:
                            if small_mask[next_y, next_x] and not visited[next_y, next_x]:
                                visited[next_y, next_x] = True
                                queue.append((next_y, next_x))

            components.append(region_pixels)

    if len(components) == 0:
        return pixel_array

    # Keep the main digit and any secondary stroke (at least 15% of its size).
    largest_area = 0
    for region in components:
        if len(region) > largest_area:
            largest_area = len(region)

    min_keep_area = max(4, int(largest_area * 0.15))
    keep_mask = np.zeros((mask_size, mask_size), dtype=bool)
    for region in components:
        if len(region) >= min_keep_area:
            for py, px in region:
                keep_mask[py, px] = True

    full_keep_mask = np.array(
        Image.fromarray(keep_mask.astype(np.uint8) * 255).resize(
            (width, height),
            Image.Resampling.NEAREST,
        )
    ) > 0

    filtered = pixel_array.copy()
    filtered[~full_keep_mask] = 0
    return filtered


def center_digit_on_canvas(digit_image):
    """Place a digit on a 28 x 28 black canvas and center it by center of mass."""
    width, height = digit_image.size
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

    paste_x = (IMAGE_SIZE - width) // 2
    paste_y = (IMAGE_SIZE - height) // 2
    canvas[paste_y:paste_y + height, paste_x:paste_x + width] = np.array(
        digit_image,
        dtype=np.float32,
    )

    total_brightness = canvas.sum()
    if total_brightness == 0:
        return Image.fromarray(canvas.astype(np.uint8))

    # Shift slightly so the center of mass sits at the center (matching MNIST).
    y_indices, x_indices = np.indices((IMAGE_SIZE, IMAGE_SIZE))
    center_y = (y_indices * canvas).sum() / total_brightness
    center_x = (x_indices * canvas).sum() / total_brightness
    shift_y = int(round(13.5 - center_y))
    shift_x = int(round(13.5 - center_x))

    shifted_canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    for y in range(IMAGE_SIZE):
        for x in range(IMAGE_SIZE):
            new_y = y + shift_y
            new_x = x + shift_x
            if 0 <= new_y < IMAGE_SIZE and 0 <= new_x < IMAGE_SIZE:
                shifted_canvas[new_y, new_x] = canvas[y, x]

    return Image.fromarray(np.clip(shifted_canvas, 0, 255).astype(np.uint8))


def prepare_grayscale_image(image, invert_colors=False):
    """Convert an uploaded image to a clean 28 x 28 MNIST-style grayscale image."""
    # Step 1: Convert to grayscale (preserving dark strokes on transparent PNGs).
    grayscale_image = convert_to_grayscale(image)
    raw_array = np.array(grayscale_image, dtype=np.float32)
    border_median = float(np.median(get_border_pixels(raw_array)))

    # Step 2: Ensure white digit on a black background (auto-invert bright backgrounds).
    if invert_colors:
        grayscale_image = ImageOps.invert(grayscale_image)
    elif border_median > 127.0:
        grayscale_image = ImageOps.invert(grayscale_image)

    # Keep genuine 28 x 28 MNIST images untouched so inference matches training exactly.
    if grayscale_image.size == (IMAGE_SIZE, IMAGE_SIZE):
        check_array = np.array(grayscale_image, dtype=np.float32)
        if float(np.median(get_border_pixels(check_array))) < 30.0 and check_array.max() > 100.0:
            return grayscale_image

    # Step 3: Remove background shadows/noise and drop tiny stray specks.
    cleaned_array = remove_background_noise(grayscale_image)
    cleaned_array = remove_small_specks(cleaned_array)

    active_pixels = np.argwhere(cleaned_array > 0)
    if len(active_pixels) == 0:
        return grayscale_image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.LANCZOS,
        )

    # Step 4: Crop tightly around the digit.
    top = int(active_pixels[:, 0].min())
    bottom = int(active_pixels[:, 0].max()) + 1
    left = int(active_pixels[:, 1].min())
    right = int(active_pixels[:, 1].max()) + 1
    cropped_array = cleaned_array[top:bottom, left:right]

    # Step 5: Thicken thin strokes once on large images; skip already-thick digits.
    digit_image = Image.fromarray(cropped_array.astype(np.uint8))
    max_side = max(digit_image.size)
    fill_ratio = float((cropped_array > 40).mean())
    if max_side > 40 and fill_ratio < 0.14:
        filter_size = max(3, min(7, (max_side // 45) * 2 + 1))
        digit_image = digit_image.filter(ImageFilter.MaxFilter(size=filter_size))

    # Step 6: Resize proportionally to fit inside a 20 x 20 box (MNIST convention).
    scale = 20.0 / max(digit_image.size)
    new_width = max(1, int(round(digit_image.size[0] * scale)))
    new_height = max(1, int(round(digit_image.size[1] * scale)))
    digit_image = digit_image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS,
    )

    # Step 7: Stretch brightness using 98th percentile so a single bright pixel
    # cannot dim the rest of the stroke.
    digit_array = np.array(digit_image, dtype=np.float32)
    nonzero_pixels = digit_array[digit_array > 0]
    if len(nonzero_pixels) > 0:
        reference = float(np.percentile(nonzero_pixels, 98))
        if reference > 0:
            digit_array = np.clip(digit_array * (255.0 / reference), 0, 255)
    digit_image = Image.fromarray(digit_array.astype(np.uint8))

    # Step 8: Place and center the digit on a 28 x 28 pure black canvas.
    centered_image = center_digit_on_canvas(digit_image)
    return centered_image


def preprocess_image(image, invert_colors=False):
    """Apply the exact same preprocessing steps used during MNIST training."""
    resized_image = prepare_grayscale_image(image, invert_colors=invert_colors)

    image_transform = transforms.Compose([
        # Convert pixel values from [0, 255] to a PyTorch tensor in [0.0, 1.0].
        transforms.ToTensor(),
        # Normalize pixels using the MNIST dataset mean and standard deviation.
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])

    image_tensor = image_transform(resized_image)

    # Add a batch dimension so shape changes from (1, 28, 28) to (1, 1, 28, 28).
    input_batch = image_tensor.unsqueeze(0)
    return input_batch


def predict_digit(image, model, invert_colors=False):
    """Predict the digit (0-9) and return probabilities for all 10 classes."""
    input_batch = preprocess_image(image, invert_colors=invert_colors)

    # Disable gradient tracking because we are only making predictions, not training.
    with torch.no_grad():
        raw_scores = model(input_batch)
        # Convert raw output scores (logits) into probabilities that sum to 1.0.
        probability_tensor = torch.softmax(raw_scores, dim=1)

    probabilities = probability_tensor[0].numpy()
    predicted_digit = int(np.argmax(probabilities))
    return predicted_digit, probabilities


def main():
    """Allow predicting a single image directly from the command line."""
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path> [--invert]")
        sys.exit(1)

    image_path = sys.argv[1]
    invert_colors = "--invert" in sys.argv[2:]

    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)

    if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(MODEL_INFO_PATH):
        print("Error: Best model not found. Run 'python train.py' first.")
        sys.exit(1)

    model, model_info = load_best_model()
    image = Image.open(image_path)
    predicted_digit, probabilities = predict_digit(
        image,
        model,
        invert_colors=invert_colors,
    )

    print(f"Loaded model from experiment: {model_info['experiment_name']}")
    print(f"Image: {image_path}")
    print(f"Predicted Digit: {predicted_digit}")
    print(f"Confidence: {probabilities[predicted_digit] * 100:.2f}%")
    print("\nProbabilities for each digit:")
    for digit in range(10):
        print(f"  Digit {digit}: {probabilities[digit] * 100:.2f}%")


if __name__ == "__main__":
    main()
