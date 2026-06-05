import argparse
import os
import time
import cv2
from harris import run_harris_pipeline, save_side_by_side


def find_image_files(images_dir):
    """Find image files recursively under images_dir."""
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths = []
    for root, _, files in os.walk(images_dir):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext in valid_ext:
                image_paths.append(os.path.join(root, name))
    return sorted(image_paths)


def sanitize_prefix(prefix: str) -> str:
    """Make the student prefix safe for filenames."""
    sanitized = prefix.replace("/", "_").replace("\\", "_")
    return sanitized


def parse_args():
    parser = argparse.ArgumentParser(description="Run Harris corner detection on two images.")
    parser.add_argument("--image1", help="Path to first input image.")
    parser.add_argument("--image2", help="Path to second input image.")
    parser.add_argument("--images-dir", default="images", help="Directory containing input images.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for output visualizations.")
    parser.add_argument("--student-prefix", default="BCS-03-0078_2025", help="Prefix for output filenames.")
    parser.add_argument("--window-size", type=int, default=5, help="Gaussian smoothing and NMS window size.")
    parser.add_argument("--k", type=float, default=0.04, help="Harris detector sensitivity parameter k.")
    parser.add_argument("--threshold-ratio", type=float, default=0.01, help="Threshold ratio for corner selection.")
    parser.add_argument("--compare-opencv", action="store_true", help="Add OpenCV comparison outputs to the pipeline.")
    parser.add_argument("--sensitivity", action="store_true", help="Run a parameter sensitivity sweep for k, window size, and threshold ratio.")
    return parser.parse_args()


def load_images(args):
    if args.image1 and args.image2:
        return [args.image1, args.image2]

    image_paths = find_image_files(args.images_dir)
    if len(image_paths) >= 2:
        print(f"Found {len(image_paths)} image files under '{args.images_dir}'. Using the first two.")
        return image_paths[:2]

    raise FileNotFoundError(
        f"Could not find two image files under '{args.images_dir}'. "
        "Provide --image1 and --image2 or add images to the directory."
    )


def run_sensitivity_tests(image_bgr, out_dir, prefix, compare_opencv=False):
    k_values = [0.02, 0.04, 0.06, 0.08]
    window_sizes = [3, 5, 7, 9]
    thresholds = [0.005, 0.01, 0.02, 0.05]

    for k in k_values:
        run_harris_pipeline(
            image_bgr=image_bgr,
            window_size=5,
            k=k,
            threshold_ratio=0.01,
            out_dir=out_dir,
            prefix=f"{prefix}_k{int(k * 100):02d}",
            make_screenshots=True,
            compare_with_opencv=compare_opencv,
        )

    for window_size in window_sizes:
        run_harris_pipeline(
            image_bgr=image_bgr,
            window_size=window_size,
            k=0.04,
            threshold_ratio=0.01,
            out_dir=out_dir,
            prefix=f"{prefix}_w{window_size}",
            make_screenshots=True,
            compare_with_opencv=compare_opencv,
        )

    for threshold_ratio in thresholds:
        run_harris_pipeline(
            image_bgr=image_bgr,
            window_size=5,
            k=0.04,
            threshold_ratio=threshold_ratio,
            out_dir=out_dir,
            prefix=f"{prefix}_t{int(threshold_ratio * 1000):03d}",
            make_screenshots=True,
            compare_with_opencv=compare_opencv,
        )


def main():
    args = parse_args()

    image_paths = load_images(args)
    os.makedirs(args.output_dir, exist_ok=True)

    student_prefix = sanitize_prefix(args.student_prefix)

    for idx, path in enumerate(image_paths, start=1):
        image_bgr = cv2.imread(path)
        if image_bgr is None:
            raise FileNotFoundError(f"Could not load: {path}")

        prefix = f"{student_prefix}_img{idx}"

        t0 = time.time()
        run_harris_pipeline(
            image_bgr=image_bgr,
            window_size=args.window_size,
            k=args.k,
            threshold_ratio=args.threshold_ratio,
            out_dir=args.output_dir,
            prefix=prefix,
            make_screenshots=True,
            compare_with_opencv=args.compare_opencv,
        )
        t1 = time.time()
        print(f"Done for {path} in {t1 - t0:.3f} seconds")

        if args.sensitivity:
            print(f"Running sensitivity tests for {path}...")
            run_sensitivity_tests(
                image_bgr=image_bgr,
                out_dir=args.output_dir,
                prefix=prefix,
                compare_opencv=args.compare_opencv,
            )

    if len(image_paths) == 2:
        save_side_by_side(
            image_paths,
            ["Image 1", "Image 2"],
            os.path.join(args.output_dir, f"{student_prefix}_side_by_side.png"),
        )


if __name__ == "__main__":
    main()
