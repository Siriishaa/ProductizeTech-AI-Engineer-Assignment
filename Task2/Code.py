import os
import sys
import cv2
import numpy as np

def find_before_after_pairs(input_dir):
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(".jpg")]
    files_set = set(files)
    pairs = []

    for f in files:
        if "~2" in f:
            continue
        name_no_ext = os.path.splitext(f)[0]
        after_name = f"{name_no_ext}~2.jpg"
        if after_name in files_set:
            pairs.append((f, after_name))
    return pairs

def detect_changes(before_img, after_img, min_area=400):
    gray_before = cv2.cvtColor(before_img, cv2.COLOR_BGR2GRAY)
    gray_after = cv2.cvtColor(after_img, cv2.COLOR_BGR2GRAY)

    gray_before = cv2.GaussianBlur(gray_before, (5, 5), 0)
    gray_after = cv2.GaussianBlur(gray_after, (5, 5), 0)

    diff = cv2.absdiff(gray_before, gray_after)

    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.dilate(thresh, kernel, iterations=2)
    thresh = cv2.erode(thresh, kernel, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, w, h))

    return boxes

def process_task_2(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    pairs = find_before_after_pairs(input_dir)

    if not pairs:
        print("No valid before/after pairs found.")
        return

    for before_name, after_name in pairs:
        before_path = os.path.join(input_dir, before_name)
        after_path = os.path.join(input_dir, after_name)

        before_img = cv2.imread(before_path)
        after_img = cv2.imread(after_path)

        if before_img is None or after_img is None:
            print(f"Skipping {before_name}: could not read images.")
            continue

        if before_img.shape != after_img.shape:
            after_img = cv2.resize(after_img, (before_img.shape[1], before_img.shape[0]))

        boxes = detect_changes(before_img, after_img)

        annotated = after_img.copy()
        for (x, y, w, h) in boxes:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)

        base_before = os.path.splitext(before_name)[0]
        out_name = f"{base_before}~3.jpg"
        out_path = os.path.join(output_dir, out_name)

        cv2.imwrite(out_path, annotated)
        print(f"Saved: {out_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python Code.py task2_input task2_output")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2]

    process_task_2(input_folder, output_folder)
