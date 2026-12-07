import cv2
import numpy as np
import os

# ================= CONFIGURATION =================
CAMERA_DEV = "/dev/video2"
CALIB_FILE = "camera_calibration.npz"   # FIX: was "calibration.npz" (doesn't exist -> silently used a fake K matrix)
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MARKER_SIZE_M = 0.05                    # 5cm = 0.05 meters
ARUCO_DICT_TYPE = cv2.aruco.DICT_4X4_50 # Adjust if using DICT_5X5 or DICT_6X6
TARGET_IDS = {0, 1, 2, 3}
# =================================================

def load_calibration(npz_path, width, height):
    """Loads camera matrix and distortion coefficients, handling common npz key names."""
    if not os.path.exists(npz_path):
        print(f"[WARNING] '{npz_path}' not found! Using fallback 1280x720 pinhole matrix.")
        K = np.array([[1000.0,    0.0, width / 2.0],
                      [   0.0, 1000.0, height / 2.0],
                      [   0.0,    0.0,         1.0]], dtype=np.float32)
        D = np.zeros((5, 1), dtype=np.float32)
        return K, D

    data = np.load(npz_path)
    files = data.files
    print(f"[INFO] Loaded calibration file with keys: {files}")

    k_keys = ['mtx', 'camera_matrix', 'K', 'camMatrix', 'intrinsic_matrix']
    d_keys = ['dist', 'dist_coeffs', 'D', 'distCoeffs', 'distortion_coefficients']

    K = next((data[k] for k in k_keys if k in files), data[files[0]]).astype(np.float32)
    D = next((data[d] for d in d_keys if d in files), data[files[1]]).astype(np.float32)

    # Sanity check: Verify optical center (cx, cy) roughly aligns with 1280x720
    cx, cy = K[0, 2], K[1, 2]
    if not (width * 0.25 < cx < width * 0.75 and height * 0.25 < cy < height * 0.75):
        print(f"[WARNING] Calibration principal point (cx={cx:.1f}, cy={cy:.1f}) looks unusual for {width}x{height}!")

    return K, D


def init_camera(device, width, height):
    """Initializes V4L2 camera with MJPG fourcc to maintain high FPS at 1280x720."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera at {device}")

    # 1. Force MJPG BEFORE resolution so V4L2 doesn't throttle to 5-10 FPS over USB 2.0
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    # 2. Set calibrated resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # 3. Verify actual hardware-negotiated resolution
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"[INFO] Camera initialized: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS")
    if actual_w != width or actual_h != height:
        print(f"[CRITICAL WARNING] Camera rejected {width}x{height} and fell back to {actual_w}x{actual_h}!")
        print("                   Your 3D solvePnP coordinates will be skewed unless K is rescaled.")

    return cap


def order_points_spatially(pts, ids_list, tvecs_list):
    """Spatially orders 4 points into [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    pts = np.array(pts, dtype=np.float32)
    y_sorted_idx = np.argsort(pts[:, 1])
    top_idx = y_sorted_idx[:2]
    btm_idx = y_sorted_idx[2:]

    tl_tr_idx = top_idx[np.argsort(pts[top_idx, 0])]
    bl_br_idx = btm_idx[np.argsort(pts[btm_idx, 0])]

    ordered_indices = [tl_tr_idx[0], tl_tr_idx[1], bl_br_idx[1], bl_br_idx[0]]

    ordered_pts = pts[ordered_indices]
    ordered_ids = [ids_list[i] for i in ordered_indices]
    ordered_tvecs = np.array([tvecs_list[i] for i in ordered_indices])

    return ordered_pts, ordered_ids, ordered_tvecs


def compute_3d_poly_area(tvecs):
    """Calculates real-world enclosed surface area (in cm^2) in 3D space."""
    p0, p1, p2, p3 = tvecs[0], tvecs[1], tvecs[2], tvecs[3]
    area1 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
    area2 = 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p0))
    return (area1 + area2) * 10000.0  # m^2 to cm^2


def main():
    camera_matrix, dist_coeffs = load_calibration(CALIB_FILE, FRAME_WIDTH, FRAME_HEIGHT)
    cap = init_camera(CAMERA_DEV, FRAME_WIDTH, FRAME_HEIGHT)

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
    aruco_params = cv2.aruco.DetectorParameters()
    aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    half_s = MARKER_SIZE_M / 2.0
    obj_points = np.array([
        [-half_s,  half_s, 0],
        [ half_s,  half_s, 0],
        [ half_s, -half_s, 0],
        [-half_s, -half_s, 0]
    ], dtype=np.float32)

    warped_window_open = False
    WARP_WIN_NAME = "Enclosed Area Feed (Dynamic ROI)"
    MAIN_WIN_NAME = "Main Camera Feed (1280x720)"

    # Allow resizable main window so 1280x720 fits comfortably alongside the ROI window
    cv2.namedWindow(MAIN_WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MAIN_WIN_NAME, 1280, 720)

    print("[INFO] Press 'q' or ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = detector.detectMarkers(gray)
        detected_targets = {}

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(display_frame, corners, ids)

            for i, marker_id in enumerate(ids.flatten()):
                marker_corners = corners[i][0]
                center_2d = np.mean(marker_corners, axis=0)

                success, rvec, tvec = cv2.solvePnP(
                    obj_points, marker_corners, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE
                )

                if success:
                    tvec_flat = tvec.flatten()
                    cv2.drawFrameAxes(display_frame, camera_matrix, dist_coeffs, rvec, tvec, 0.03)

                    x_cm, y_cm, z_cm = tvec_flat * 100.0
                    label = f"ID:{marker_id} ({x_cm:.1f}, {y_cm:.1f}, {z_cm:.1f})cm"
                    
                    pt_pos = (int(marker_corners[0][0]), int(marker_corners[0][1]) - 12)
                    # Scaled font (0.6) and thickness (2) for 1280x720 legibility
                    cv2.putText(display_frame, label, pt_pos,
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    if marker_id in TARGET_IDS:
                        detected_targets[marker_id] = (center_2d, tvec_flat, marker_corners)

        if len(detected_targets) == 4:
            pts_2d = [detected_targets[m_id][0] for m_id in TARGET_IDS]
            ids_list = list(TARGET_IDS)
            tvecs_3d = [detected_targets[m_id][1] for m_id in TARGET_IDS]

            ordered_pts_2d, ordered_ids, ordered_tvecs = order_points_spatially(pts_2d, ids_list, tvecs_3d)
            poly_pts = ordered_pts_2d.astype(np.int32).reshape((-1, 1, 2))

            # Shade enclosed rectangle
            overlay = display_frame.copy()
            cv2.fillPoly(overlay, [poly_pts], (0, 200, 0))
            cv2.addWeighted(overlay, 0.35, display_frame, 0.65, 0, display_frame)
            cv2.polylines(display_frame, [poly_pts], isClosed=True, color=(0, 255, 0), thickness=3)

            # Compute 3D dimensions & Centroid XYZ
            centroid_3d_cm = np.mean(ordered_tvecs, axis=0) * 100.0
            width_top_cm = np.linalg.norm(ordered_tvecs[1] - ordered_tvecs[0]) * 100.0
            width_btm_cm = np.linalg.norm(ordered_tvecs[2] - ordered_tvecs[3]) * 100.0
            height_left_cm = np.linalg.norm(ordered_tvecs[3] - ordered_tvecs[0]) * 100.0
            height_right_cm = np.linalg.norm(ordered_tvecs[2] - ordered_tvecs[1]) * 100.0

            avg_w_cm = (width_top_cm + width_btm_cm) / 2.0
            avg_h_cm = (height_left_cm + height_right_cm) / 2.0
            area_cm2 = compute_3d_poly_area(ordered_tvecs)

            center_px = np.mean(ordered_pts_2d, axis=0).astype(int)
            hud_lines = [
                f"Center XYZ: ({centroid_3d_cm[0]:.1f}, {centroid_3d_cm[1]:.1f}, {centroid_3d_cm[2]:.1f}) cm",
                f"Span: {avg_w_cm:.1f}cm x {avg_h_cm:.1f}cm",
                f"3D Area: {area_cm2:.1f} cm^2"
            ]
            for idx, line in enumerate(hud_lines):
                y_offset = center_px[1] - 30 + (idx * 28)
                cv2.putText(display_frame, line, (center_px[0] - 140, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Dynamic Warped ROI Window
            px_w_top = np.linalg.norm(ordered_pts_2d[1] - ordered_pts_2d[0])
            px_w_btm = np.linalg.norm(ordered_pts_2d[2] - ordered_pts_2d[3])
            max_px_w = max(int(max(px_w_top, px_w_btm)), 100)

            px_h_left = np.linalg.norm(ordered_pts_2d[3] - ordered_pts_2d[0])
            px_h_right = np.linalg.norm(ordered_pts_2d[2] - ordered_pts_2d[1])
            max_px_h = max(int(max(px_h_left, px_h_right)), 100)

            dst_pts = np.array([
                [0, 0],
                [max_px_w - 1, 0],
                [max_px_w - 1, max_px_h - 1],
                [0, max_px_h - 1]
            ], dtype=np.float32)

            M = cv2.getPerspectiveTransform(ordered_pts_2d, dst_pts)
            warped_feed = cv2.warpPerspective(frame, M, (max_px_w, max_px_h))

            cv2.imshow(WARP_WIN_NAME, warped_feed)
            warped_window_open = True

        else:
            if warped_window_open:
                cv2.destroyWindow(WARP_WIN_NAME)
                warped_window_open = False

            missing = TARGET_IDS - set(detected_targets.keys())
            cv2.putText(display_frame, f"Waiting for IDs: {sorted(list(missing))}", (25, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)

        cv2.imshow(MAIN_WIN_NAME, display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
