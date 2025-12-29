import cv2
import numpy as np
import os
import imutils
from numba import jit


# ================================================================
# 1) HOMOGRAPHY ESTIMATION (SIFT + RANSAC)
# ================================================================
def compute_alignment_matrix(imgL, imgR, ratio_thresh=0.75):
    """
    Computes a homography that maps the right image onto the left image
    using SIFT keypoints, Lowe's ratio test and RANSAC.
    """
    grayL = cv2.cvtColor(imgL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imgR, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(grayL, None)
    kp2, des2 = sift.detectAndCompute(grayR, None)

    if des1 is None or des2 is None:
        return None

    matcher = cv2.BFMatcher()
    matches = matcher.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < ratio_thresh * n.distance:
            good_matches.append(m)

    if len(good_matches) < 4:
        return None

    src_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    return H


# ================================================================
# 2) WARPING + DISTANCE-BASED BLENDING
# ================================================================
def warp_and_blend(imgL, imgR, H):
    """
    Warps the right image into the coordinate system of the left image
    and blends both images using distance-transform-based weighting.
    """
    hL, wL = imgL.shape[:2]
    hR, wR = imgR.shape[:2]

    corners_L = np.float32([[0, 0], [0, hL], [wL, hL], [wL, 0]]).reshape(-1, 1, 2)
    corners_R = np.float32([[0, 0], [0, hR], [wR, hR], [wR, 0]]).reshape(-1, 1, 2)

    warped_corners_R = cv2.perspectiveTransform(corners_R, H)
    all_points = np.concatenate((corners_L, warped_corners_R), axis=0)

    x_min, y_min = np.int32(all_points.min(axis=0).ravel() - 0.5)
    x_max, y_max = np.int32(all_points.max(axis=0).ravel() + 0.5)

    translation = [-x_min, -y_min]
    H_translation = np.array([
        [1, 0, translation[0]],
        [0, 1, translation[1]],
        [0, 0, 1]
    ])

    final_H = H_translation.dot(H)
    canvas_w, canvas_h = x_max - x_min, y_max - y_min

    warped_R = cv2.warpPerspective(imgR, final_H, (canvas_w, canvas_h))
    warped_L = cv2.warpAffine(
        imgL,
        np.float32([[1, 0, translation[0]], [0, 1, translation[1]]]),
        (canvas_w, canvas_h)
    )

    mask_L = cv2.cvtColor(warped_L, cv2.COLOR_BGR2GRAY) > 0
    mask_R = cv2.cvtColor(warped_R, cv2.COLOR_BGR2GRAY) > 0

    dist_L = cv2.distanceTransform(mask_L.astype(np.uint8), cv2.DIST_L2, 5)
    dist_R = cv2.distanceTransform(mask_R.astype(np.uint8), cv2.DIST_L2, 5)

    cv2.normalize(dist_L, dist_L, 0, 1.0, cv2.NORM_MINMAX)
    cv2.normalize(dist_R, dist_R, 0, 1.0, cv2.NORM_MINMAX)

    dist_L = cv2.merge([dist_L] * 3)
    dist_R = cv2.merge([dist_R] * 3)

    blended = (
        warped_L.astype(np.float32) * dist_L +
        warped_R.astype(np.float32) * dist_R
    ) / (dist_L + dist_R + 1e-6)

    return blended.astype(np.uint8)


# ================================================================
# 3) MAXIMUM VALID RECTANGLE CROPPING (FAST / NUMBA)
# ================================================================
def crop_stitched_image(stitched, canvas_color="black"):
    """
    Computes the largest axis-aligned rectangle that contains only
    valid (non-canvas) pixels in the stitched image.
    """
    print("[INFO] cropping...")

    h, w = stitched.shape[:2]
    gray = cv2.cvtColor(stitched, cv2.COLOR_BGR2GRAY)

    if canvas_color == "black":
        thresh = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)[1]
    else:
        thresh = cv2.threshold(gray, 254, 255, cv2.THRESH_BINARY_INV)[1]

    contours = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = imutils.grab_contours(contours)
    c = max(contours, key=cv2.contourArea)

    mask_inner = np.zeros(stitched.shape, dtype=np.uint8)
    cv2.fillPoly(mask_inner, [c], (255, 255, 255))
    mask_outer = ~mask_inner

    outer_idx = np.where(mask_outer == [255])

    stitched = stitched.astype(np.float32)
    stitched[outer_idx] = -255
    stitched /= 255.0

    @jit(nopython=True)
    def max_rectangle():
        height = np.zeros(w, dtype=np.int32)
        left = np.zeros(w, dtype=np.int32)
        right = np.zeros(w, dtype=np.int32)

        max_area = 0
        ll = rr = hh = nl = 0

        for i in range(h):
            for j in range(w):
                m = max(stitched[i, j][0],
                        stitched[i, j][1],
                        stitched[i, j][2])
                height[j] = 0 if m < 0 else height[j] + 1

            for j in range(w):
                left[j] = j
                while left[j] > 0 and height[j] <= height[left[j] - 1]:
                    left[j] = left[left[j] - 1]

            for j in range(w - 1, -1, -1):
                right[j] = j
                while right[j] < w - 1 and height[j] <= height[right[j] + 1]:
                    right[j] = right[right[j] + 1]

            for j in range(w):
                area = (right[j] - left[j] + 1) * height[j]
                if area > max_area:
                    max_area = area
                    ll, rr, hh, nl = left[j], right[j], height[j], i

        return ll, rr, hh, nl

    ll, rr, hh, nl = max_rectangle()

    stitched *= 255
    return stitched[nl - hh + 1: nl + 2, ll: rr + 1].astype(np.uint8)


# ================================================================
# 4) BATCH PIPELINE (AUTO PAIRING)
# ================================================================
def stitch_all_pairs(input_dir="input", output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)

    files = os.listdir(input_dir)
    left_images = [f for f in files if f.endswith("_left.png")]

    for left_name in left_images:
        base_name = left_name.replace("_left.png", "")
        right_name = f"{base_name}_right.png"

        left_path = os.path.join(input_dir, left_name)
        right_path = os.path.join(input_dir, right_name)

        if not os.path.exists(right_path):
            print(f"[WARNING] Missing right image for: {base_name}")
            continue

        print(f"\n[INFO] Processing scene: {base_name}")

        imgL = cv2.imread(left_path)
        imgR = cv2.imread(right_path)

        H = compute_alignment_matrix(imgL, imgR)
        if H is None:
            print(f"[ERROR] Homography failed for: {base_name}")
            continue

        stitched = warp_and_blend(imgL, imgR, H)

        stitched_path = os.path.join(
            output_dir, f"{base_name}_smart_stitched_result.png"
        )
        cv2.imwrite(stitched_path, stitched)
        print(f"[OK] Saved: {stitched_path}")

        cropped = crop_stitched_image(stitched)

        cropped_path = os.path.join(
            output_dir, f"{base_name}_smart_stitched_result_cropped.png"
        )
        cv2.imwrite(cropped_path, cropped)
        print(f"[OK] Saved: {cropped_path}")


# ================================================================
# ENTRY POINT
# ================================================================
if __name__ == "__main__":
    stitch_all_pairs(
        input_dir="input",
        output_dir="output"
    )
