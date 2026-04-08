import cv2
import numpy as np

# Global state
hsv_lower = None      # Combined lower HSV bound from all sampled patches
hsv_upper = None      # Combined upper HSV bound from all sampled patches
selected_bgr = None   # BGR of last click for swatch display
click_count = 0       # Number of samples taken
PATCH_SIZE = 21       # Sample a 21x21 patch around click


def on_mouse_click(event, x, y, flags, param):
    """Sample a patch and EXPAND the HSV range to include it."""
    global hsv_lower, hsv_upper, selected_bgr, click_count
    if event == cv2.EVENT_LBUTTONDOWN:
        frame = param["frame"]
        if frame is None:
            return
        h, w = frame.shape[:2]
        half = PATCH_SIZE // 2
        y1, y2 = max(0, y - half), min(h, y + half + 1)
        x1, x2 = max(0, x - half), min(w, x + half + 1)

        patch_bgr = frame[y1:y2, x1:x2]
        patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)

        mean = patch_hsv.mean(axis=0)
        std = patch_hsv.std(axis=0)

        mult = param.get("multiplier", 2.0)

        # Build range for this patch
        min_spread = np.array([5, 10, 10], dtype=np.float32)
        spread = np.maximum(std * mult, min_spread)

        patch_lower = np.clip(mean - spread, [0, 0, 0], [180, 255, 255]).astype(np.uint8)
        patch_upper = np.clip(mean + spread, [0, 0, 0], [180, 255, 255]).astype(np.uint8)

        # Expand existing range to include this new patch
        if hsv_lower is None:
            hsv_lower = patch_lower
            hsv_upper = patch_upper
        else:
            hsv_lower = np.minimum(hsv_lower, patch_lower)
            hsv_upper = np.maximum(hsv_upper, patch_upper)

        click_count += 1
        selected_bgr = tuple(int(c) for c in patch_bgr.reshape(-1, 3).mean(axis=0))
        b, g, r = selected_bgr
        print(f"Sample #{click_count} at ({x},{y}) -> RGB({r},{g},{b})")
        print(f"  Combined range: H[{hsv_lower[0]}-{hsv_upper[0]}] "
              f"S[{hsv_lower[1]}-{hsv_upper[1]}] V[{hsv_lower[2]}-{hsv_upper[2]}]")


def main():
    global hsv_lower, hsv_upper, selected_bgr, click_count

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera.")
        return

    window_name = "Color Mask Tool"
    cv2.namedWindow(window_name)

    cv2.createTrackbar("Range (x10)", window_name, 20, 60, lambda x: None)

    cb_data = {"frame": None, "multiplier": 2.0}
    cv2.setMouseCallback(window_name, on_mouse_click, cb_data)

    prev_mask = None

    print("Controls:")
    print("  Click       - sample a wall area (click multiple spots to cover the whole wall)")
    print("  R           - reset all samples")
    print("  Q / ESC     - quit")
    print()
    print("Click different parts of the wall to cover all its shades.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame.")
            break

        cb_data["frame"] = frame.copy()
        cb_data["multiplier"] = cv2.getTrackbarPos("Range (x10)", window_name) / 10.0

        if hsv_lower is not None and hsv_upper is not None:
            # Convert to HSV
            blurred = cv2.GaussianBlur(frame, (5, 5), 0)
            hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

            # Mask pixels within the combined HSV range
            mask = cv2.inRange(hsv, hsv_lower, hsv_upper)

            # Morphological cleanup
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            # Temporal smoothing
            if prev_mask is not None and prev_mask.shape == mask.shape:
                blended = cv2.addWeighted(mask.astype(np.float32), 0.7,
                                          prev_mask.astype(np.float32), 0.3, 0)
                mask = (blended > 127).astype(np.uint8) * 255
            prev_mask = mask.copy()

            # Apply: black out matched region in HSV, convert back
            hsv_out = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hsv_out[mask > 0] = (0, 0, 0)
            frame = cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)

            # Show info
            if selected_bgr is not None:
                b, g, r = selected_bgr
                cv2.rectangle(frame, (10, 10), (60, 60), selected_bgr, -1)
                cv2.rectangle(frame, (10, 10), (60, 60), (0, 0, 0), 2)
                cv2.putText(frame, f"Samples: {click_count}", (70, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"RGB({r},{g},{b})", (70, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            prev_mask = None

        fh, fw = frame.shape[:2]
        cv2.putText(frame, "Click wall spots | R=Reset | Q=Quit",
                    (10, fh - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        elif key == ord("r"):
            hsv_lower = None
            hsv_upper = None
            selected_bgr = None
            prev_mask = None
            click_count = 0
            print("Mask reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
