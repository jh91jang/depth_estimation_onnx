import os
from glob import glob
from urllib.request import urlretrieve
from typing import Dict, List, Optional, Tuple

import argparse
import numpy as np
from PIL import Image
import cv2
import onnxruntime as ort
from tqdm import tqdm

MODEL_CATALOG: Dict[str, Dict] = {
    # Legacy MiDaS small (fast, lower accuracy). Input typically NCHW 1x3x256x256.
    "midas_v21_small_256": {
        "url": "https://huggingface.co/julienkay/sentis-MiDaS/resolve/main/onnx/midas_v21_small_256.onnx",
        "path": "models/midas_v21_small_256.onnx",
        "input_size": (256, 256),  # (H, W)
        "layout": "NCHW",
        # MiDaS small uses a simple normalization close to (x - 0.5) / 0.5
        "normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "keep_aspect": False,  # warp to square is acceptable for this small model
    },
    # Depth Anything V1 ONNX (pre-exported weights hosted on GitHub)
    # Reference repo: https://github.com/fabio-sim/Depth-Anything-ONNX
    "depth_anything_v1_vits14_518": {
        "url": "https://raw.githubusercontent.com/fabio-sim/Depth-Anything-ONNX/main/weights/depth_anything_vits14.onnx",
        "path": "models/depth_anything_vits14.onnx",
        "input_size": (518, 518),
        "layout": "NCHW",
        "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "keep_aspect": False,
    },
    "depth_anything_v1_vitb14_518": {
        "url": "https://raw.githubusercontent.com/fabio-sim/Depth-Anything-ONNX/main/weights/depth_anything_vitb14.onnx",
        "path": "models/depth_anything_vitb14.onnx",
        "input_size": (518, 518),
        "layout": "NCHW",
        "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "keep_aspect": False,
    },
    "depth_anything_v1_vitl14_518": {
        "url": "https://raw.githubusercontent.com/fabio-sim/Depth-Anything-ONNX/main/weights/depth_anything_vitl14.onnx",
        "path": "models/depth_anything_vitl14.onnx",
        "input_size": (518, 518),
        "layout": "NCHW",
        "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "keep_aspect": False,
    },
    # Depth Anything V2 ONNX (latest). Public direct links may change; prefer manual placement or releases.
    # Keep as optional with manual download to path below.
    "depth_anything_v2_vits_518": {
        "url": "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx",
        "path": "models/depth_anything_v2_vits.onnx",
        "input_size": (518, 518),
        "layout": "NCHW",
        "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "keep_aspect": False,
    },
    "depth_anything_v2_vits_518_dynamic": {
        "url": "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits_dynamic.onnx",
        "path": "models/depth_anything_v2_vits_dynamic.onnx",
        "input_size": (518, 518),
        "layout": "NCHW",
        "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "keep_aspect": False,
    },
}

def download_model(url: Optional[str], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        print(f"Model already exists at {path}")
        return
    if not url:
        print(f"Model path not found and no download URL provided: {path}.")
        print(
            "Provide the ONNX manually or switch to a model with auto-download (e.g., --model depth_anything_v1_vits14_518)."
        )
        return
    print(f"Downloading model from {url}")
    urlretrieve(url, path)

def choose_providers() -> List[str]:
    available = ort.get_available_providers()
    # Prefer GPU/accelerated providers when available
    for pref in [
        "CUDAExecutionProvider",
        "CoreMLExecutionProvider",
        "ROCMExecutionProvider",
        "OpenVINOExecutionProvider",
        "DmlExecutionProvider",  # DirectML (Windows)
    ]:
        if pref in available:
            return [pref, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def warp_resize(img: Image.Image, target_width: int, target_height: int) -> Image.Image:
    return img.resize((target_width, target_height), Image.BILINEAR)


def resize_with_aspect_ratio_and_padding(
    img: Image.Image, target_width: int, target_height: int
) -> Image.Image:
    orig_width, orig_height = img.size
    original_aspect = orig_width / max(1, orig_height)
    target_aspect = target_width / max(1, target_height)

    if original_aspect > target_aspect:
        new_width = target_width
        new_height = int(round(target_width / original_aspect))
    else:
        new_height = target_height
        new_width = int(round(target_height * original_aspect))

    img_resized = img.resize((new_width, new_height), Image.BILINEAR)
    new_img = Image.new("RGB", (target_width, target_height), (0, 0, 0))  # black padding
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    new_img.paste(img_resized, (paste_x, paste_y))
    return new_img


def preprocess_image(
    img: Image.Image,
    input_h: int,
    input_w: int,
    layout: str,
    mean: List[float],
    std: List[float],
    keep_aspect: bool,
) -> np.ndarray:
    # Resize
    if keep_aspect:
        img_r = resize_with_aspect_ratio_and_padding(img, input_w, input_h)
    else:
        img_r = warp_resize(img, input_w, input_h)

    # To numpy [0,1]
    img_np = np.asarray(img_r).astype(np.float32) / 255.0
    # Normalize
    img_np = (img_np - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)

    # To NCHW/NHWC
    if layout.upper() == "NCHW":
        img_np = np.transpose(img_np, (2, 0, 1))[np.newaxis, :]
    else:
        img_np = img_np[np.newaxis, :]
    return img_np.astype(np.float32)

def run_depth_estimation_on_folder(
    base_folder: str,
    model_key: str,
    providers_cli: Optional[str] = None,
    save_16bit: bool = False,
    model_path_override: Optional[str] = None,
) -> None:
    if model_key not in MODEL_CATALOG:
        raise ValueError(f"Unknown model: {model_key}. Available: {list(MODEL_CATALOG.keys())}")

    model_info = MODEL_CATALOG[model_key]
    model_url = model_info.get("url")
    model_path = model_path_override or model_info["path"]
    input_h, input_w = model_info["input_size"]
    layout = model_info["layout"]
    norm = model_info["normalize"]
    keep_aspect = model_info.get("keep_aspect", False)

    download_model(model_url, model_path)
    if not os.path.exists(model_path):
        print(f"Model file not found at {model_path}.")
        if not model_url:
            print(
                "No auto-download URL for this model. Either place the ONNX file at the expected path "
                f"or pass --model-path to specify a custom path."
            )
        return

    # Choose providers
    if providers_cli:
        providers = [p.strip() for p in providers_cli.split(",") if p.strip()]
    else:
        providers = choose_providers()
    print(f"Using providers: {providers}")

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)

    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    ishape = input_meta.shape  # might include dynamic dims

    # If the model embeds a static shape, prefer it; else use catalog defaults
    def as_int(x, fallback: int) -> int:
        try:
            return int(x)
        except Exception:
            return fallback

    if isinstance(ishape, (list, tuple)) and len(ishape) == 4:
        # Detect layout from channel position when possible
        c_idx = None
        for idx in range(4):
            if ishape[idx] == 3:
                c_idx = idx
                break
        if c_idx is not None:
            layout = "NCHW" if c_idx == 1 else ("NHWC" if c_idx == 3 else layout)
        # Extract H/W depending on layout
        if layout == "NCHW":
            input_h = as_int(ishape[2], input_h)
            input_w = as_int(ishape[3], input_w)
        else:
            input_h = as_int(ishape[1], input_h)
            input_w = as_int(ishape[2], input_w)

    img_folder = os.path.join(base_folder, "images")
    depth_folder = os.path.join(base_folder, "depth")
    os.makedirs(depth_folder, exist_ok=True)

    img_files = sorted(
        glob(os.path.join(img_folder, "*.jpg"))
        + glob(os.path.join(img_folder, "*.jpeg"))
        + glob(os.path.join(img_folder, "*.png"))
        + glob(os.path.join(img_folder, "*.bmp"))
    )
    if not img_files:
        print(f"No images found in {img_folder}. Exiting.")
        return

    for img_path in tqdm(img_files, desc=f"Processing {base_folder}"):
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Warning: Could not open image {img_path}, skipping. Error: {e}")
            continue

        orig_w, orig_h = img.size

        # Preprocess per model
        input_tensor = preprocess_image(
            img=img,
            input_h=input_h,
            input_w=input_w,
            layout=layout,
            mean=norm["mean"],
            std=norm["std"],
            keep_aspect=keep_aspect,
        )

        pred = session.run(None, {input_name: input_tensor})[0]

        # Squeeze and get HxW
        if pred.ndim == 4:
            # (N, C, H, W) or (N, H, W, C)
            if layout == "NCHW":
                pred = pred[0]
                pred = pred[0] if pred.shape[0] == 1 else np.mean(pred, axis=0)
            else:  # NHWC
                pred = pred[0]
                pred = pred[..., 0] if pred.shape[-1] == 1 else np.mean(pred, axis=-1)
        elif pred.ndim == 3:
            # (N, H, W)
            pred = pred[0]
        elif pred.ndim == 2:
            pass
        else:
            raise RuntimeError(f"Unexpected model output shape: {pred.shape}")

        # Resize prediction back to original image size
        pred_resized = cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

        # Normalize for visualization or save as 16-bit
        min_v = float(np.nanmin(pred_resized))
        max_v = float(np.nanmax(pred_resized))
        if save_16bit:
            # Scale to uint16 for better precision in downstream tasks
            disp = (pred_resized - min_v) / (max_v - min_v + 1e-8)
            disp_u16 = (disp * 65535.0).clip(0, 65535).astype(np.uint16)
            out_img = disp_u16
            out_ext = ".png"  # 16-bit PNG
        else:
            disp = (pred_resized - min_v) / (max_v - min_v + 1e-8)
            disp_u8 = (disp * 255.0).clip(0, 255).astype(np.uint8)
            out_img = disp_u8
            out_ext = ".png"

        out_path = os.path.join(
            depth_folder, os.path.splitext(os.path.basename(img_path))[0] + f"_depth{out_ext}"
        )

        success = cv2.imwrite(out_path, out_img)
        if not success:
            print(f"Error: Failed to save depth image to {out_path}")
        else:
            print(f"Saved depth map: {out_path}")

    print(f"-> Finished processing folder: {base_folder}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run monocular depth estimation on a base folder. "
            "Place images under '<base_folder>/images' and outputs go to '<base_folder>/depth'."
        )
    )
    parser.add_argument(
        "base_folder",
        type=str,
        help="Path to the base folder containing an 'images' subfolder",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="depth_anything_v1_vits14_518",
        choices=list(MODEL_CATALOG.keys()),
        help=(
            "Which ONNX model to use. Default uses Depth Anything V1 ViT-S (518) with auto-download. "
            "For V2, use 'depth_anything_v2_vits_518' and place the ONNX manually or pass --model-path."
        ),
    )
    parser.add_argument(
        "--providers",
        type=str,
        default=None,
        help=(
            "Comma-separated list of ONNX Runtime providers to use (e.g. 'CUDAExecutionProvider,CPUExecutionProvider'). "
            "If omitted, providers are auto-selected based on availability."
        ),
    )
    parser.add_argument(
        "--save-16bit",
        action="store_true",
        help="Save 16-bit PNG depth (better for downstream); default saves 8-bit grayscale PNG",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Override the model path if you have a custom ONNX location",
    )
    args = parser.parse_args()

    run_depth_estimation_on_folder(
        base_folder=args.base_folder,
        model_key=args.model,
        providers_cli=args.providers,
        save_16bit=bool(args.save_16bit),
        model_path_override=args.model_path,
    )

