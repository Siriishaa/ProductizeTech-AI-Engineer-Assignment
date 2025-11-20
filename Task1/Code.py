# task_1_code.py

import os
import sys
import cv2
import numpy as np


def find_pairs(input_dir):
    """
    Find image pairs in the form:
        XXXX_T.JPG (thermal)
        XXXX_Z.JPG (RGB)
    Returns list of (base_id, thermal_file, rgb_file)
    """
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(".jpg")]
    file_map = {}

    for f in files:
        name_no_ext = os.path.splitext(f)[0]  # e.g. "0001_T"
        if name_no_ext.endswith("_T") or name_no_ext.endswith("_t"):
            base = name_no_ext[:-2]  # remove "_T"
            file_map.setdefault(base, {})["T"] = f
        elif name_no_ext.endswith("_Z") or name_no_ext.endswith("_z"):
            base = name_no_ext[:-2]  # remove "_Z"
            file_map.setdefault(base, {})["Z"] = f

    pairs = []
    for base, d in file_map.items():
        if "T" in d and "Z" in d:
            pairs.append((base, d["T"], d["Z"]))
    return pairs


def align_thermal_to_rgb(rgb_img, thermal_img):
    """
    Align thermal image to RGB using ORB feature matching + homography.
    Returns aligned thermal image (same size as RGB).
    """
    # Make thermal same size as RGB as a starting point
    thermal_resized = cv2.resize(
        thermal_img, (rgb_img.shape[1], rgb_img.shape[0])
    )

    # Convert to grayscale for feature detection
    gray_rgb = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)
    gray_th = cv2.cvtColor(thermal_resized, cv2.COLOR_BGR2GRAY)

    # Detect features with ORB
    orb = cv2.ORB_create(5000)
    kp1, des1 = orb.detectAndCompute(gray_th, None)
    kp2, des2 = orb.detectAndCompute(gray_rgb, None)

    # Fallback if not enough features
    if des1 is None or des2 is None:
        return thermal_resized

    # Match descriptors
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    if len(matches) < 10:
        # Not enough good matches -> just return resized
        return thermal_resized

    # Sort matches by distance (best first)
    matches = sorted(matches, key=lambda x: x.distance)[:100]

    # Extract matched points
    pts_th = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_rgb = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Compute homography
    H, mask = cv2.findHomography(pts_th, pts_rgb, cv2.RANSAC, 5.0)

    if H is None:
        return thermal_resized

    # Warp thermal to RGB space
    aligned_thermal = cv2.warpPerspective(
        thermal_resized, H, (rgb_img.shape[1], rgb_img.shape[0])
    )
    return aligned_thermal


def process_task_1(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    pairs = find_pairs(input_dir)

    if not pairs:
        print("No valid image pairs found in:", input_dir)
        return

    for base, thermal_name, rgb_name in pairs:
        thermal_path = os.path.join(input_dir, thermal_name)
        rgb_path = os.path.join(input_dir, rgb_name)

        thermal = cv2.imread(thermal_path, cv2.IMREAD_ANYCOLOR)
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)

        if thermal is None or rgb is None:
            print(f"Skipping {base}: could not read images.")
            continue

        aligned_thermal = align_thermal_to_rgb(rgb, thermal)

        # If thermal is grayscale, add a pseudocolor to make overlay clearer
        if len(aligned_thermal.shape) == 2 or aligned_thermal.shape[2] == 1:
            aligned_color = cv2.applyColorMap(
                aligned_thermal if len(aligned_thermal.shape) == 2 else aligned_thermal[:, :, 0],
                cv2.COLORMAP_JET
            )
        else:
            aligned_color = aligned_thermal

        # Overlay thermal on top of RGB (RGB geometry unchanged)
        overlay = cv2.addWeighted(rgb, 0.6, aligned_color, 0.4, 0)

        out_name = f"{base}_AT.JPG"
        out_path = os.path.join(output_dir, out_name)
        cv2.imwrite(out_path, overlay)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    # Usage: python task_1_code.py <input_folder> <output_folder>
    if len(sys.argv) < 3:
        print("Usage: python task_1_code.py <input_folder> <output_folder>")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2]

    process_task_1(input_folder, output_folder)
