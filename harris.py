import os
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt


def to_gray(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale float32 [0,1]"""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # keep as 0..1 or keep raw scale; either works. We'll normalize for stability.
    gray /= 255.0
    return gray


def sobel_gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Ix and Iy using Sobel 3x3 (from scratch via convolution using cv2.filter2D).
    Returns Ix, Iy (float32).
    """
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=np.float32)

    sobel_y = np.array([[-1, -2, -1],
                        [ 0,  0,  0],
                        [ 1,  2,  1]], dtype=np.float32)

    Ix = cv2.filter2D(gray, ddepth=-1, kernel=sobel_x, borderType=cv2.BORDER_REFLECT)
    Iy = cv2.filter2D(gray, ddepth=-1, kernel=sobel_y, borderType=cv2.BORDER_REFLECT)
    return Ix, Iy


def gaussian_smooth(M: np.ndarray, window_size: int) -> np.ndarray:
    """
    Apply Gaussian smoothing to each component in the 2x2 structure tensor.

    M shape: (H, W, 3) where channels are [Ix2, Iy2, IxIy]
    """
    # sigma selection: simple heuristic
    sigma = max(0.5, window_size / 6.0)
    ksize = window_size
    if ksize % 2 == 0:
        ksize += 1  # enforce odd

    smoothed = np.zeros_like(M)
    for c in range(3):
        smoothed[:, :, c] = cv2.GaussianBlur(
            M[:, :, c],
            ksize=(ksize, ksize),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT
        )
    return smoothed


def structure_tensor(Ix: np.ndarray, Iy: np.ndarray, window_size: int) -> np.ndarray:
    """
    Compute Ix^2, Iy^2, IxIy then smooth with Gaussian.

    Returns M with shape (H, W, 3):
      M[...,0] = Ix^2
      M[...,1] = Iy^2
      M[...,2] = IxIy
    """
    Ix2 = Ix * Ix
    Iy2 = Iy * Iy
    IxIy = Ix * Iy
    M = np.stack([Ix2, Iy2, IxIy], axis=-1).astype(np.float32)
    M = gaussian_smooth(M, window_size)
    return M


def harris_response(M: np.ndarray, k: float) -> np.ndarray:
    """
    Compute R = det(M) - k * trace(M)^2 for each pixel.

    For each pixel:
      det = (Ix2 * Iy2) - (IxIy)^2
      trace = Ix2 + Iy2
    """
    Ix2 = M[..., 0]
    Iy2 = M[..., 1]
    IxIy = M[..., 2]

    det = (Ix2 * Iy2) - (IxIy * IxIy)
    trace = Ix2 + Iy2
    R = det - k * (trace ** 2)
    return R


def non_max_suppression(R: np.ndarray,
                         window_size: int,
                         threshold_ratio: float) -> np.ndarray:
    """
    Threshold + local maxima suppression.

    keep pixels where:
      R > threshold_ratio * max(R)
    then keep local maxima in window_size x window_size.

    Returns binary mask (H,W) of corners.
    """
    R_copy = R.copy()
    max_R = np.max(R_copy)
    if max_R <= 0:
        return np.zeros_like(R_copy, dtype=np.uint8)

    threshold = threshold_ratio * max_R
    candidates = R_copy > threshold

    # local maxima using dilation-like approach
    # use odd kernel size
    nms_size = window_size
    if nms_size % 2 == 0:
        nms_size += 1

    # cv2.dilate to get local maximum in neighborhood
    kernel = np.ones((nms_size, nms_size), np.uint8)
    R_dilated = cv2.dilate(R_copy, kernel=kernel)

    local_max = R_copy == R_dilated
    corners = candidates & local_max
    return corners.astype(np.uint8)


def draw_corners(image_bgr: np.ndarray, corners_mask: np.ndarray) -> np.ndarray:
    """Overlay corners as red circles on the image."""
    out = image_bgr.copy()
    ys, xs = np.where(corners_mask == 1)
    for (x, y) in zip(xs, ys):
        cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), -1)
    return out


def save_heatmap(path: str, image: np.ndarray, title: str = ""):
    """Save a heatmap with colorbar."""
    plt.figure(figsize=(7, 5))
    plt.imshow(image, cmap='jet')
    plt.colorbar()
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_side_by_side(paths, titles, save_path):
    imgs = []
    for p in paths:
        imgs.append(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))

    plt.figure(figsize=(14, 5))
    for i, img in enumerate(imgs):
        plt.subplot(1, len(imgs), i + 1)
        plt.imshow(img)
        plt.title(titles[i])
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def run_opencv_harris(image_bgr: np.ndarray,
                      k: float = 0.04,
                      threshold_ratio: float = 0.01,
                      block_size: int = 2,
                      ksize: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run OpenCV's cornerHarris and return raw response, binary corners, and overlay."""
    gray = to_gray(image_bgr)
    gray_uint8 = (gray * 255.0).astype(np.uint8)
    R = cv2.cornerHarris(gray_uint8, blockSize=block_size, ksize=ksize, k=k)

    max_R = np.max(R)
    if max_R <= 0:
        corners = np.zeros_like(R, dtype=np.uint8)
    else:
        corners = (R > threshold_ratio * max_R).astype(np.uint8)

    overlay = draw_corners(image_bgr, corners)
    return R, corners, overlay


def run_harris_pipeline(image_bgr: np.ndarray,
                         window_size: int,
                         k: float,
                         threshold_ratio: float,
                         out_dir: str,
                         prefix: str,
                         make_screenshots: bool = True,
                         compare_with_opencv: bool = False):
    """
    Runs the full pipeline and returns:
      Ix, Iy, M, R, corners_mask, overlay_image_bgr
    """
    os.makedirs(out_dir, exist_ok=True)

    gray = to_gray(image_bgr)

    # 2.1 Gradient Computation
    Ix, Iy = sobel_gradients(gray)

    # 2.2 Structure Tensor
    M = structure_tensor(Ix, Iy, window_size)

    # 2.3 Corner Response
    R = harris_response(M, k)

    # 2.4 Non-Maximum Suppression
    corners_mask = non_max_suppression(R, window_size=window_size, threshold_ratio=threshold_ratio)

    overlay = draw_corners(image_bgr, corners_mask)

    if make_screenshots:
        # Screenshot 2: grayscale + Ix, Iy heatmaps
        save_heatmap(os.path.join(out_dir, f"{prefix}_01_gray.png"), gray, "Grayscale")
        save_heatmap(os.path.join(out_dir, f"{prefix}_02_Ix.png"), Ix, "Ix (Sobel)")
        save_heatmap(os.path.join(out_dir, f"{prefix}_03_Iy.png"), Iy, "Iy (Sobel)")

        # Screenshot 3: Ix^2, Iy^2, IxIy after smoothing
        save_heatmap(os.path.join(out_dir, f"{prefix}_04_Ix2_smooth.png"), M[..., 0], "Ix^2 (smoothed)")
        save_heatmap(os.path.join(out_dir, f"{prefix}_05_Iy2_smooth.png"), M[..., 1], "Iy^2 (smoothed)")
        save_heatmap(os.path.join(out_dir, f"{prefix}_06_IxIy_smooth.png"), M[..., 2], "IxIy (smoothed)")

        # Screenshot 4: R heatmap for this k
        save_heatmap(os.path.join(out_dir, f"{prefix}_07_R_k_{k:.2f}.png"), R, f"Harris response R (k={k:.2f})")

        # Screenshot 5: overlay corners
        cv2.imwrite(os.path.join(out_dir, f"{prefix}_08_corners_overlay.png"), overlay)

        if compare_with_opencv:
            R_cv, corners_cv, overlay_cv = run_opencv_harris(image_bgr, k=k, threshold_ratio=threshold_ratio)
            R_cv_norm = cv2.normalize(R_cv, None, 0.0, 1.0, cv2.NORM_MINMAX)
            save_heatmap(os.path.join(out_dir, f"{prefix}_09_opencv_R_k_{k:.2f}.png"), R_cv_norm, f"OpenCV Harris response R (k={k:.2f})")
            cv2.imwrite(os.path.join(out_dir, f"{prefix}_10_opencv_corners_overlay.png"), overlay_cv)

    return Ix, Iy, M, R, corners_mask, overlay