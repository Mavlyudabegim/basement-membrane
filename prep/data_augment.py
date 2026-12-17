"""
================================================================================
Geometric transformations are appropriate only when the corresponding
rotations and reflections preserve the scientific meaning of the TEM
structures being investigated. The suitability of these transformations
should therefore be evaluated according to the imaging geometry and
morphometric research objectives.

================================================================================
"""

from pathlib import Path
import cv2
import numpy as np



# ==========================================================
# 1. CONFIGURATION
# ==========================================================

IMAGE_DIR = Path("outputs/check_data")
MASK_DIR = Path("data/masks")

OUTPUT_DIR = Path("TEM_dataset/augmented_dataset")

OUT_IMAGES = OUTPUT_DIR / "images"
OUT_MASKS = OUTPUT_DIR / "masks"

OUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUT_MASKS.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {".png", ".jpeg"}


# ==========================================================
# 2. LOAD IMAGE AND MASK
# ==========================================================

def load_image(path, is_mask=False):

    if is_mask:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read file: {path}")

    return image


# ==========================================================
# 3. GEOMETRIC AUGMENTATION
# ==========================================================

def get_transformations(image, mask):

    transformations = {

        "original": (image, mask),

        "rot90": (
            np.rot90(image, 1),
            np.rot90(mask, 1)
        ),

        "rot180": (
            np.rot90(image, 2),
            np.rot90(mask, 2)
        ),

        "rot270": (
            np.rot90(image, 3),
            np.rot90(mask, 3)
        ),

        "horizontal_flip": (
            np.fliplr(image),
            np.fliplr(mask)
        ),

        "vertical_flip": (
            np.flipud(image),
            np.flipud(mask)
        ),

        "transpose": (
            np.swapaxes(image, 0, 1),
            np.swapaxes(mask, 0, 1)
        ),

        "anti_transpose": (
            np.flip(
                np.swapaxes(image, 0, 1),
                axis=(0, 1)
            ),
            np.flip(
                np.swapaxes(mask, 0, 1),
                axis=(0, 1)
            )
        )
    }

    return {
        name: (
            np.ascontiguousarray(img),
            np.ascontiguousarray(msk)
        )
        for name, (img, msk) in transformations.items()
    }


# ==========================================================
# 4. SAVE AUGMENTED IMAGE AND MASK
# ==========================================================

def save_pair(image, mask, filename):

    image_path = OUT_IMAGES / filename

    # Save image as JPG
    if not cv2.imwrite(str(image_path), image):
        raise IOError(f"Could not save image: {image_path}")

    # Save mask as PNG to avoid lossy compression
    mask_name = Path(filename).stem + ".png"
    mask_path = OUT_MASKS / mask_name

    if not cv2.imwrite(str(mask_path), mask):
        raise IOError(f"Could not save mask: {mask_path}")


# ==========================================================
# 5. PROCESS DATASET
# ==========================================================

image_files = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in SUPPORTED_EXTENSIONS
)

if not image_files:
    raise RuntimeError("No JPG/JPEG images found!")

total_pairs = 0

for image_path in image_files:

    # Find corresponding mask using the same filename
    mask_path = next(
        (
            p for p in MASK_DIR.iterdir()
            if p.stem == image_path.stem
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        None
    )

    if mask_path is None:
        raise FileNotFoundError(
            f"Matching mask not found for {image_path.name}"
        )

    image = load_image(image_path)
    mask = load_image(mask_path, is_mask=True)

    # Check image and mask dimensions
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Dimension mismatch: {image_path.name}"
        )

    if mask.ndim != 2:
        raise ValueError(
            f"Mask must be single-channel grayscale: {mask_path.name}"
        )

    # Generate all geometric transformations
    transformations = get_transformations(image, mask)

    for name, (aug_image, aug_mask) in transformations.items():

        # Verify paired dimensions
        assert aug_image.shape[:2] == aug_mask.shape[:2]

        # Verify exact image pixel preservation in memory
        assert np.array_equal(
            np.sort(aug_image.ravel()),
            np.sort(image.ravel())
        )

        # Verify mask labels are unchanged
        assert np.array_equal(
            np.unique(aug_mask),
            np.unique(mask)
        )

        filename = f"{image_path.stem}_{name}.jpg"

        save_pair(
            aug_image,
            aug_mask,
            filename
        )

        total_pairs += 1

    print(f"Completed: {image_path.name}")

# ==========================================================
# 6. SUMMARY
# ==========================================================

print("\n====================================")
print("AUGMENTATION COMPLETED SUCCESSFULLY")
print("====================================")

print("Original images:", len(image_files))
print("Transformations per image: 8")
print("Total generated pairs:", total_pairs)

print("\nImages:", OUT_IMAGES)
print("Masks:", OUT_MASKS)
