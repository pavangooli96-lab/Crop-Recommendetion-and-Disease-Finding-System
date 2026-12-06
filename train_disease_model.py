"""
train_disease_model.py
----------------------
Builds or loads leaf image samples from `dataset/disease_images/<class_name>/`,
extracts computer-vision color/texture/lesion features via `disease_model.py`,
trains a Random Forest classifier, and saves `models/disease_model.pkl`.
Also generates demo leaf sample images in `static/images/samples/`.
"""

import os
import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from disease_model import DISEASE_CLASSES, FEATURE_NAMES, extract_leaf_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DATASET_DIR = os.path.join(BASE_DIR, "dataset", "disease_images")
MODEL_DIR = os.path.join(BASE_DIR, "models")
DISEASE_MODEL_PATH = os.path.join(MODEL_DIR, "disease_model.pkl")
SAMPLES_DIR = os.path.join(BASE_DIR, "static", "images", "samples")

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _generate_synthetic_leaf(disease_class: str, rng: np.random.Generator) -> np.ndarray:
    """Create a 256x256 realistic leaf image with varied background and pathology."""
    h, w = 256, 256

    # Background variety (off-white, warm soil, light gray, soft outdoor bokeh)
    bg_choices = [
        np.array([235, 238, 234], dtype=np.float32),
        np.array([210, 198, 182], dtype=np.float32),
        np.array([138, 114, 92], dtype=np.float32),
        np.array([245, 245, 240], dtype=np.float32),
    ]
    base_bg = bg_choices[int(rng.integers(0, len(bg_choices)))]
    noise_bg = rng.normal(0, 7, (h, w, 3)).astype(np.float32)
    img = np.clip(base_bg + noise_bg, 0, 255).astype(np.uint8)

    # Leaf mask using rotated ellipse / tapered shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cx = int(rng.integers(116, 140))
    cy = int(rng.integers(116, 140))
    ax1 = int(rng.integers(58, 88))
    ax2 = int(rng.integers(36, 56))
    angle = int(rng.integers(-35, 35))
    cv2.ellipse(mask, (cx, cy), (ax1, ax2), angle, 0, 360, 255, -1)

    # Base healthy green color in RGB
    green_r = int(rng.integers(36, 78))
    green_g = int(rng.integers(115, 178))
    green_b = int(rng.integers(28, 68))

    leaf_layer = np.zeros_like(img, dtype=np.float32)
    leaf_layer[:, :, 0] = green_r
    leaf_layer[:, :, 1] = green_g
    leaf_layer[:, :, 2] = green_b

    # Natural leaf texture + veins
    leaf_layer += rng.normal(0, 6, (h, w, 3)).astype(np.float32)
    leaf_uint8 = np.clip(leaf_layer, 0, 255).astype(np.uint8)

    rad = np.deg2rad(angle)
    dx, dy = int(np.cos(rad) * ax1 * 0.9), int(np.sin(rad) * ax1 * 0.9)
    vein_color = (max(green_r - 12, 10), min(green_g + 22, 240), max(green_b - 5, 10))
    cv2.line(leaf_uint8, (cx - dx, cy - dy), (cx + dx, cy + dy), vein_color, 2)
    for t in (-0.5, -0.25, 0.0, 0.25, 0.5):
        vx = int(cx + dx * t)
        vy = int(cy + dy * t)
        px = int(-np.sin(rad) * ax2 * 0.72)
        py = int(np.cos(rad) * ax2 * 0.72)
        cv2.line(leaf_uint8, (vx, vy), (vx + px, vy + py), vein_color, 1)
        cv2.line(leaf_uint8, (vx, vy), (vx - px, vy - py), vein_color, 1)

    # Apply class-specific pathology inside the leaf
    leaf_coords = np.argwhere(mask > 0)
    n_pts = len(leaf_coords)

    if disease_class == "Healthy":
        # Subtle natural variation only
        if rng.random() < 0.25 and n_pts > 0:
            pt = leaf_coords[int(rng.integers(0, n_pts))]
            cv2.circle(leaf_uint8, (int(pt[1]), int(pt[0])), 2, (90, 120, 45), -1)

    elif disease_class == "Leaf Blight":
        # Large irregular dark brown/black necrotic blotches with slight yellow margin
        num_blotches = int(rng.integers(2, 6))
        for _ in range(num_blotches):
            pt = leaf_coords[int(rng.integers(0, n_pts))]
            py, px = int(pt[0]), int(pt[1])
            r_outer = int(rng.integers(14, 30))
            r_inner = max(r_outer - int(rng.integers(3, 6)), 6)
            cv2.ellipse(
                leaf_uint8,
                (px, py),
                (r_outer, int(r_outer * rng.uniform(0.65, 1.1))),
                int(rng.integers(0, 180)),
                0,
                360,
                (int(rng.integers(140, 180)), int(rng.integers(135, 165)), 40),
                -1,
            )
            cv2.ellipse(
                leaf_uint8,
                (px, py),
                (r_inner, int(r_inner * rng.uniform(0.65, 1.0))),
                int(rng.integers(0, 180)),
                0,
                360,
                (int(rng.integers(45, 90)), int(rng.integers(30, 58)), int(rng.integers(15, 35))),
                -1,
            )

    elif disease_class == "Powdery Mildew":
        # White / light gray powdery fungal patches on top of leaf
        overlay = leaf_uint8.copy().astype(np.float32)
        num_patches = int(rng.integers(6, 15))
        patch_mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(num_patches):
            pt = leaf_coords[int(rng.integers(0, n_pts))]
            py, px = int(pt[0]), int(pt[1])
            rad_p = int(rng.integers(10, 26))
            cv2.circle(patch_mask, (px, py), rad_p, float(rng.uniform(0.6, 0.92)), -1)
        patch_mask = cv2.GaussianBlur(patch_mask, (15, 15), 0)
        white_col = np.array([238.0, 240.0, 236.0], dtype=np.float32)
        alpha = patch_mask[:, :, None]
        blended = overlay * (1.0 - alpha) + white_col * alpha
        leaf_uint8 = np.clip(blended, 0, 255).astype(np.uint8)

    elif disease_class == "Leaf Rust":
        # Many small vivid orange / cinnamon rust pustules
        num_pustules = int(rng.integers(24, 58))
        for _ in range(num_pustules):
            pt = leaf_coords[int(rng.integers(0, n_pts))]
            py, px = int(pt[0]), int(pt[1])
            rad_r = int(rng.integers(2, 6))
            rust_col = (
                int(rng.integers(185, 238)),
                int(rng.integers(72, 128)),
                int(rng.integers(10, 36)),
            )
            cv2.circle(leaf_uint8, (px, py), rad_r, rust_col, -1)

    elif disease_class == "Leaf Spot":
        # Many small/medium discrete dark brown spots with thin yellow halos
        num_spots = int(rng.integers(16, 42))
        for _ in range(num_spots):
            pt = leaf_coords[int(rng.integers(0, n_pts))]
            py, px = int(pt[0]), int(pt[1])
            rad_s = int(rng.integers(3, 7))
            cv2.circle(
                leaf_uint8,
                (px, py),
                rad_s + 2,
                (int(rng.integers(175, 215)), int(rng.integers(170, 205)), 45),
                -1,
            )
            cv2.circle(
                leaf_uint8,
                (px, py),
                rad_s,
                (int(rng.integers(50, 88)), int(rng.integers(32, 58)), int(rng.integers(18, 36))),
                -1,
            )

    elif disease_class == "Yellow Mosaic / Chlorosis":
        # Widespread mottled yellowing across the leaf without black necrosis
        yellow_mask = np.zeros((h, w), dtype=np.float32)
        num_zones = int(rng.integers(10, 22))
        for _ in range(num_zones):
            pt = leaf_coords[int(rng.integers(0, n_pts))]
            py, px = int(pt[0]), int(pt[1])
            rad_y = int(rng.integers(12, 28))
            cv2.circle(yellow_mask, (px, py), rad_y, float(rng.uniform(0.65, 0.98)), -1)
        yellow_mask = cv2.GaussianBlur(yellow_mask, (17, 17), 0)[:, :, None]
        yellow_col = np.array([216.0, 204.0, 48.0], dtype=np.float32)
        blended = leaf_uint8.astype(np.float32) * (1.0 - yellow_mask) + yellow_col * yellow_mask
        leaf_uint8 = np.clip(blended, 0, 255).astype(np.uint8)

    # Composite leaf onto background
    mask_3 = (mask > 0)[:, :, None]
    composite = np.where(mask_3, leaf_uint8, img)
    return composite


def ensure_dataset_and_samples(samples_per_class: int = 80) -> None:
    """Populate `dataset/disease_images` and `static/images/samples` if empty."""
    rng = np.random.default_rng(42)

    for disease_class in DISEASE_CLASSES:
        folder_name = disease_class.replace(" / ", "_").replace(" ", "_").lower()
        class_dir = os.path.join(IMAGE_DATASET_DIR, folder_name)
        os.makedirs(class_dir, exist_ok=True)
        existing = [f for f in os.listdir(class_dir) if f.lower().endswith(VALID_EXTENSIONS)]
        if len(existing) < 20:
            for idx in range(samples_per_class):
                arr = _generate_synthetic_leaf(disease_class, rng)
                out_file = os.path.join(class_dir, f"{folder_name}_{idx:03d}.png")
                Image.fromarray(arr).save(out_file)

    # Save 4 sample test images for one-click UI testing
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    sample_targets = [
        ("Healthy", "healthy_leaf.png"),
        ("Leaf Blight", "leaf_blight.png"),
        ("Powdery Mildew", "powdery_mildew.png"),
        ("Leaf Rust", "leaf_rust.png"),
    ]
    for cls_name, fname in sample_targets:
        sample_path = os.path.join(SAMPLES_DIR, fname)
        if not os.path.exists(sample_path):
            arr = _generate_synthetic_leaf(cls_name, rng)
            Image.fromarray(arr).save(sample_path)


def train_and_save_disease_model() -> None:
    """Load leaf images, extract features, train classifier, and save artifact."""
    ensure_dataset_and_samples()

    X_list = []
    y_list = []

    for disease_class in DISEASE_CLASSES:
        folder_name = disease_class.replace(" / ", "_").replace(" ", "_").lower()
        class_dir = os.path.join(IMAGE_DATASET_DIR, folder_name)
        files = [
            os.path.join(class_dir, f)
            for f in sorted(os.listdir(class_dir))
            if f.lower().endswith(VALID_EXTENSIONS)
        ]
        for fpath in files:
            feats, _ = extract_leaf_features(fpath)
            X_list.append(feats)
            y_list.append(disease_class)

    X = np.vstack(X_list)
    y = np.array(y_list)
    print(f"Loaded {len(X)} leaf images across {len(set(y))} disease classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    eval_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=180, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    eval_pipe.fit(X_train, y_train)
    y_pred = eval_pipe.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nDisease Model Validation Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    final_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=180, random_state=42, n_jobs=-1
                ),
            ),
        ]
    )
    final_pipe.fit(X, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    artifact = {
        "model": final_pipe,
        "feature_names": FEATURE_NAMES,
        "classes": list(final_pipe.classes_),
        "validation_accuracy": round(float(accuracy * 100), 2),
        "sample_count": int(len(X)),
    }
    joblib.dump(artifact, DISEASE_MODEL_PATH)
    print(f"Trained disease model saved to: {DISEASE_MODEL_PATH}")


if __name__ == "__main__":
    train_and_save_disease_model()
