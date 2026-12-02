"""Standalone script to execute official VGGT inference on Google Colab or an NVIDIA GPU workstation.

Usage in Google Colab / GPU environment:
----------------------------------------
1. Open a Google Colab notebook with a GPU runtime (Runtime -> Change runtime type -> T4 GPU / A100).
2. Install dependencies:
     pip install torch torchvision
     pip install git+https://github.com/facebookresearch/vggt.git
3. Upload outputs/vggt_gerrard_hall_30/gerrard_hall_30_images.zip and manifest.json.
4. Run this script:
     python run_vggt_colab.py
5. Download the generated `vggt_output_gerrard_hall_30.npz` and `vggt_inference_metadata.json`
   and place them in `outputs/vggt_gerrard_hall_30/`.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description="Run official VGGT inference on 30 Gerrard Hall images.")
    parser.add_argument("--images_zip", type=str, default="gerrard_hall_30_images.zip", help="Path to input images zip")
    parser.add_argument("--manifest", type=str, default="manifest.json", help="Path to ImageManifest JSON")
    parser.add_argument("--output_dir", type=str, default="./", help="Directory to save export artifacts")
    parser.add_argument("--model_name", type=str, default="facebook/VGGT-1B", help="VGGT pretrained model identifier")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("  OFFICIAL VGGT GPU INFERENCE RUNNER")
    print("============================================================")

    # 1. Hardware verification
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. VGGT feed-forward inference requires an NVIDIA GPU. "
            "Please run this script on Google Colab (GPU runtime) or an NVIDIA GPU workstation."
        )

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"  Target Device:        {device} ({gpu_name})")
    print(f"  PyTorch Version:      {torch.__version__}")
    print(f"  CUDA Available:       Yes (Compute Capability: {torch.cuda.get_device_capability(0)})")

    # 2. Extract input images
    zip_path = Path(args.images_zip).resolve()
    extract_dir = out_dir / "unzipped_images"
    extract_dir.mkdir(parents=True, exist_ok=True)
    if zip_path.is_file():
        print(f"  Extracting images from: {zip_path.name}...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_dir)
    else:
        print(f"  Images zip not found at {zip_path}, assuming images are already in {extract_dir}...")

    # 3. Load manifest and verify image order
    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    filenames = manifest_data["selected_image_filenames"]
    print(f"  Loaded manifest:      {len(filenames)} images")
    print(f"  First 3 views:        {filenames[:3]}")
    print(f"  Last 3 views:         {filenames[-3:]}")

    # Check that all image files exist
    ordered_image_paths = []
    for fname in filenames:
        p = extract_dir / fname
        if not p.is_file():
            # Try looking in parent or current directory
            candidates = list(out_dir.glob(f"**/{fname}"))
            if candidates:
                p = candidates[0]
            else:
                raise FileNotFoundError(f"Image {fname} listed in manifest not found in {extract_dir}.")
        ordered_image_paths.append(str(p))

    # 4. Import official VGGT
    print("\n  Loading official VGGT model...")
    try:
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
    except ImportError as e:
        raise ImportError(
            "Could not import official VGGT. Please install it via:\n"
            "pip install git+https://github.com/facebookresearch/vggt.git"
        ) from e

    model = VGGT.from_pretrained(args.model_name).eval().to(device)
    print(f"  Model loaded successfully: {args.model_name}")

    # 5. Preprocess images strictly in manifest order
    print(f"  Preprocessing {len(ordered_image_paths)} images strictly in manifest order...")
    images = load_and_preprocess_images(ordered_image_paths).to(device)
    print(f"  Batch tensor shape:   {images.shape}")

    # 6. Run inference
    print("\n  Executing model forward pass...")
    torch.cuda.synchronize()
    start_time = time.time()

    with torch.no_grad():
        predictions = model(images)

    torch.cuda.synchronize()
    runtime_sec = time.time() - start_time
    print(f"  Inference finished in: {runtime_sec:.2f} seconds ({runtime_sec / len(filenames):.2f} s/view)")

    # 7. Extract official output tensors
    # Squeeze batch dimension (B=1)
    pred_cameras = predictions["pred_cameras"][0].detach().cpu().numpy().astype(np.float64)
    world_points = predictions["world_points"][0].detach().cpu().numpy().astype(np.float64)
    world_points_conf = predictions["world_points_conf"][0].detach().cpu().numpy().astype(np.float64)

    depth_maps = None
    if "depth" in predictions and predictions["depth"] is not None:
        depth_maps = predictions["depth"][0].detach().cpu().numpy().astype(np.float64)

    intrinsics = None
    if "intrinsics" in predictions and predictions["intrinsics"] is not None:
        intrinsics = predictions["intrinsics"][0].detach().cpu().numpy().astype(np.float64)

    depth_conf = None
    if "depth_conf" in predictions and predictions["depth_conf"] is not None:
        depth_conf = predictions["depth_conf"][0].detach().cpu().numpy().astype(np.float64)

    print("\n  Tensor Dimensions:")
    print(f"    pred_cameras:       {pred_cameras.shape} (OpenCV w2c)")
    print(f"    world_points:       {world_points.shape}")
    print(f"    world_points_conf:  {world_points_conf.shape}")
    if depth_maps is not None:
        print(f"    depth_maps:         {depth_maps.shape}")

    # 8. Save compressed export package (.npz)
    output_npz = out_dir / "vggt_output_gerrard_hall_30.npz"
    export_dict = {
        "pred_cameras": pred_cameras,
        "world_points": world_points,
        "world_points_conf": world_points_conf,
        "image_filenames": np.array(filenames, dtype=str),
    }
    if depth_maps is not None:
        export_dict["depth_maps"] = depth_maps
    if intrinsics is not None:
        export_dict["intrinsics"] = intrinsics
    if depth_conf is not None:
        export_dict["depth_conf"] = depth_conf

    np.savez_compressed(output_npz, **export_dict)
    print(f"\n  Exported VGGT predictions to: {output_npz} ({output_npz.stat().st_size / 1024 / 1024:.2f} MB)")

    # 9. Save metadata report
    meta_json = out_dir / "vggt_inference_metadata.json"
    meta_data = {
        "execution_date": datetime.now().isoformat(),
        "model_name": args.model_name,
        "gpu_device": gpu_name,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.version.cuda else "unknown",
        "num_views": len(filenames),
        "manifest_used": manifest_path.name,
        "inference_runtime_seconds": float(runtime_sec),
        "camera_convention": "OpenCV world-to-camera (w2c)",
        "output_npz": output_npz.name,
        "image_filenames": filenames,
        "raw_confidence_min": float(np.min(world_points_conf)),
        "raw_confidence_max": float(np.max(world_points_conf)),
        "raw_confidence_mean": float(np.mean(world_points_conf)),
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta_data, f, indent=2)

    print(f"  Exported metadata report to:  {meta_json}")
    print("============================================================")
    print("  EXECUTION COMPLETE.")
    print("============================================================")


if __name__ == "__main__":
    main()
