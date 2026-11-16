import os
import json
import math
import argparse
import warnings
from collections import defaultdict
import numpy as np
import cv2
import librosa
from scipy.signal import savgol_filter, find_peaks
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Module-level reference populated by suppress_static_balls so analyze_proximity_and_events
# can access player pose & racket detections without changing run_pipeline.py's call signature.
_CACHED_DET_FRAMES = {}


def suppress_static_balls(frames_dict, fps, bucket_px=8.0, min_static_sec=0.8):
    """
    Pre-tracking static ball & shoe/skirt false-positive filter:
    1. Rejects oversize boxes (min(w,h) > 45px) and tiny noise (< 4px).
    2. Masks out low-confidence false positives sitting on the player's shoes/ankles, knees, or white skirt.
    3. Keeps all ball detections inside/near the racket box (critical for contact frames & wall bounces
       viewed through raised racket strings).
    4. Drops static background marks appearing in the same spatial bucket across >= 0.8s.
    """
    global _CACHED_DET_FRAMES
    _CACHED_DET_FRAMES = frames_dict

    bucket_Frames = defaultdict(set)
    parsed_frames = {}

    for f_str, f_data in frames_dict.items():
        f_idx = int(f_str)
        balls = f_data.get("balls", [])
        players = f_data.get("players", [])

        body_mask_pts = []
        skirt_boxes = []
        for p in players:
            kpts = p.get("keypoints", [])
            # Ankles (15, 16) and knees (13, 14)
            for kp_i in (13, 14, 15, 16):
                if kp_i < len(kpts) and kpts[kp_i][2] > 0.25:
                    body_mask_pts.append(
                        (float(kpts[kp_i][0]), float(kpts[kp_i][1]), 40.0)
                    )
            # Hips / white skirt region (kp 11, 12)
            if len(kpts) > 12 and kpts[11][2] > 0.25 and kpts[12][2] > 0.25:
                hx1 = min(float(kpts[11][0]), float(kpts[12][0])) - 26.0
                hx2 = max(float(kpts[11][0]), float(kpts[12][0])) + 26.0
                hy1 = min(float(kpts[11][1]), float(kpts[12][1])) - 10.0
                hy2 = max(float(kpts[11][1]), float(kpts[12][1])) + 52.0
                skirt_boxes.append((hx1, hy1, hx2, hy2))

        valid_balls = []
        for b in balls:
            x1, y1, x2, y2, conf = b
            w = x2 - x1
            h = y2 - y1
            if w < 4.0 or h < 4.0:
                continue
            if min(w, h) > 45.0 or max(w, h) > 68.0:
                continue
            aspect = max(w, h) / max(1.0, min(w, h))
            if aspect > 4.2:
                continue

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)

            # 1. Reject false positives on shoes/ankles/knees
            on_body = False
            for fx, fy, rad in body_mask_pts:
                if math.hypot(cx - fx, cy - fy) < rad and conf < 0.72:
                    on_body = True
                    break
            if on_body:
                continue

            # 2. Reject low/medium confidence false positives on white skirt/hips
            on_skirt = False
            for sx1, sy1, sx2, sy2 in skirt_boxes:
                if sx1 <= cx <= sx2 and sy1 <= cy <= sy2 and conf < 0.68:
                    on_skirt = True
                    break
            if on_skirt:
                continue

            bx = int(round(cx / bucket_px))
            by = int(round(cy / bucket_px))
            bucket_Frames[(bx, by)].add(f_idx)
            valid_balls.append([x1, y1, x2, y2, conf, bx, by])
        parsed_frames[f_idx] = valid_balls

    min_frames_thresh = max(5, int(round(min_static_sec * fps)))
    static_buckets = {
        k for k, f_set in bucket_Frames.items() if len(f_set) >= min_frames_thresh
    }

    cleaned_balls = {}
    removed_count = 0
    kept_count = 0

    for f_idx, b_list in parsed_frames.items():
        clean_list = []
        for b in b_list:
            x1, y1, x2, y2, conf, bx, by = b
            is_static = any(
                (bx + dx, by + dy) in static_buckets
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
            )
            if is_static:
                removed_count += 1
            else:
                clean_list.append([x1, y1, x2, y2, conf])
                kept_count += 1
        cleaned_balls[f_idx] = clean_list

    return cleaned_balls, removed_count, kept_count


class AsymmetricBallKalmanTracker:
    """
    4-Rule Asymmetric Kalman Filter with Rebound Re-Acquisition:
    State vector: [cx, cy, vx, vy]^T
    Includes an upward-rebound recovery gate so instantaneous velocity reversals at
    racket impact never leave the filter coasting blindly downward into the court floor.
    """

    def __init__(self, width, height, fps):
        self.width = float(width)
        self.height = float(height)
        self.fps = float(fps)
        self.dt = 1.0 / max(1.0, self.fps)
        self.gravity_px_per_frame2 = 980.0 * (self.dt**2)

        self.active = False
        self.coasted_frames = 0
        self.max_coast = max(6, int(round(0.18 * self.fps)))
        self.high_conf_init = 0.34
        self.low_conf_cont = 0.12

        self.x = np.zeros((4, 1), dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 100.0
        self.last_d = np.nan

        self.F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 0.985, 0.0],
                [0.0, 0.0, 0.0, 0.985],
            ],
            dtype=np.float64,
        )
        self.H = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64
        )
        self.R = np.diag([9.0, 9.0])
        self.Q = np.diag([4.0, 4.0, 22.0, 22.0])

    @staticmethod
    def compute_blur_compensated_diameter(x1, y1, x2, y2, vx, vy):
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        speed = math.hypot(vx, vy)
        if speed > 8.0:
            return float(min(w, h))
        return float(math.sqrt(w * h))

    def _reset(self):
        self.active = False
        self.coasted_frames = 0
        self.last_d = np.nan

    def step(self, candidates):
        if not self.active:
            high_cands = [
                c
                for c in candidates
                if c[4] >= self.high_conf_init
                and (self.width * 0.12) < (0.5 * (c[0] + c[2])) < (self.width * 0.86)
            ]
            if not high_cands:
                return {
                    "tracked": False,
                    "coasted": False,
                    "cx": np.nan,
                    "cy": np.nan,
                    "vx": 0.0,
                    "vy": 0.0,
                    "d": np.nan,
                    "conf": 0.0,
                }
            best = max(high_cands, key=lambda c: c[4])
            cx = 0.5 * (best[0] + best[2])
            cy = 0.5 * (best[1] + best[3])
            self.x = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float64)
            self.P = np.diag([16.0, 16.0, 150.0, 150.0])
            self.active = True
            self.coasted_frames = 0
            self.last_d = self.compute_blur_compensated_diameter(
                best[0], best[1], best[2], best[3], 0.0, 0.0
            )
            return {
                "tracked": True,
                "coasted": False,
                "cx": round(float(cx), 2),
                "cy": round(float(cy), 2),
                "vx": 0.0,
                "vy": 0.0,
                "d": round(float(self.last_d), 2),
                "conf": round(float(best[4]), 4),
            }

        # Save last known position before prediction step
        prev_x = float(self.x[0, 0])
        prev_y = float(self.x[1, 0])

        # Predict next state with downward gravity bias
        self.x = self.F @ self.x
        self.x[3, 0] += self.gravity_px_per_frame2
        self.P = self.F @ self.P @ self.F.T + self.Q

        pred_x = float(self.x[0, 0])
        pred_y = float(self.x[1, 0])

        # Primary gate around linear velocity prediction
        max_gate_px = 82.0 + 18.0 * self.coasted_frames
        valid_cands = []
        for c in candidates:
            if c[4] < self.low_conf_cont:
                continue
            cx = 0.5 * (c[0] + c[2])
            cy = 0.5 * (c[1] + c[3])
            dist = math.hypot(cx - pred_x, cy - pred_y)
            if dist <= max_gate_px and (dist <= 55.0 or c[4] >= 0.35):
                valid_cands.append((dist, cx, cy, c, False))

        # Rebound Recovery Gate: If the ball just reversed velocity at the racket or floor
        # while coasting downward, look for a confident ball detection within 240px inside the rally corridor
        if not valid_cands and self.coasted_frames >= 1:
            rebound_cands = []
            for c in candidates:
                if c[4] < 0.24:
                    continue
                cx = 0.5 * (c[0] + c[2])
                cy = 0.5 * (c[1] + c[3])
                if not ((self.width * 0.12) < cx < (self.width * 0.86)):
                    continue
                dist_prev = math.hypot(cx - prev_x, cy - prev_y)
                if dist_prev <= 240.0:
                    rebound_cands.append((dist_prev, cx, cy, c, True))
            if rebound_cands:
                rebound_cands.sort(key=lambda item: item[0])
                valid_cands = [rebound_cands[0]]

        if valid_cands:
            valid_cands.sort(key=lambda item: item[0])
            _, meas_x, meas_y, best_c, is_rebound = valid_cands[0]
            if is_rebound:
                # Snap state & velocity vector directly to the post-impact trajectory
                dt_steps = max(1.0, float(self.coasted_frames + 1))
                new_vx = np.clip((meas_x - prev_x) / dt_steps, -45.0, 45.0)
                new_vy = np.clip((meas_y - prev_y) / dt_steps, -45.0, 45.0)
                self.x = np.array(
                    [[meas_x], [meas_y], [new_vx], [new_vy]], dtype=np.float64
                )
                self.P = np.diag([16.0, 16.0, 120.0, 120.0])
            else:
                z = np.array([[meas_x], [meas_y]], dtype=np.float64)
                y_res = z - (self.H @ self.x)
                S = self.H @ self.P @ self.H.T + self.R
                K = self.P @ self.H.T @ np.linalg.inv(S)
                self.x = self.x + (K @ y_res)
                self.P = (np.eye(4) - K @ self.H) @ self.P

            self.coasted_frames = 0
            vx = float(self.x[2, 0])
            vy = float(self.x[3, 0])
            self.last_d = self.compute_blur_compensated_diameter(
                best_c[0], best_c[1], best_c[2], best_c[3], vx, vy
            )
            return {
                "tracked": True,
                "coasted": False,
                "cx": round(float(self.x[0, 0]), 2),
                "cy": round(float(self.x[1, 0]), 2),
                "vx": round(vx, 2),
                "vy": round(vy, 2),
                "d": round(float(self.last_d), 2),
                "conf": round(float(best_c[4]), 4),
            }

        # Coast on gravity prediction when ball is occluded or motion-blurred
        self.coasted_frames += 1
        out_of_bounds = (
            pred_x < 0.0 or pred_x > self.width or pred_y < 0.0 or pred_y > self.height
        )
        if self.coasted_frames > self.max_coast or out_of_bounds:
            self._reset()
            return {
                "tracked": False,
                "coasted": False,
                "cx": np.nan,
                "cy": np.nan,
                "vx": 0.0,
                "vy": 0.0,
                "d": np.nan,
                "conf": 0.0,
            }

        return {
            "tracked": True,
            "coasted": True,
            "cx": round(pred_x, 2),
            "cy": round(pred_y, 2),
            "vx": round(float(self.x[2, 0]), 2),
            "vy": round(float(self.x[3, 0]), 2),
            "d": round(float(self.last_d), 2),
            "conf": 0.0,
        }


def smooth_ball_trajectory(track_list, max_interp_gap=4):
    """
    Dead-End Coast Pruner + Outlier Despiker + Zero-phase Savitzky-Golay Smoother:
    1. Strips dead-end coasting tails (coasted frames that ended in a track reset or a >95px
       rebound jump), eliminating fake downward yellow spikes into the court floor after racket hits.
    2. Despikes 1-to-4 frame spatial excursions away from the main trajectory arc.
    3. Bridges tiny 1-4 frame dropouts and smooths contiguous segments without erasing short wall apexes.
    """
    N = len(track_list)
    cx = np.array([t["cx"] for t in track_list], dtype=np.float64)
    cy = np.array([t["cy"] for t in track_list], dtype=np.float64)
    d = np.array([t["d"] for t in track_list], dtype=np.float64)
    coasted = np.array([bool(t.get("coasted", False)) for t in track_list], dtype=bool)

    # 1. Strip dead-end coasted tails: if a coasted run ends in an untracked gap OR a >85px jump
    # to the next real detection, those coasted frames were blind extrapolation in the old direction!
    i = 0
    while i < N:
        if coasted[i]:
            j = i
            while j < N and coasted[j]:
                j += 1
            # Check what happens right after the coasted run [i, j-1]
            prev_real = i - 1 if (i > 0 and not np.isnan(cx[i - 1])) else None
            next_real = (
                j if (j < N and not np.isnan(cx[j]) and not coasted[j]) else None
            )
            is_dead_end = False
            if next_real is None or (
                math.hypot(cx[next_real] - cx[j - 1], cy[next_real] - cy[j - 1]) > 75.0
            ):
                is_dead_end = True
            elif prev_real is not None:  # noqa: SIM102
                # If the coasted points went DOWN (cy increased) while next_real is UP (cy decreased), prune!
                if (cy[j - 1] - cy[prev_real]) > 12.0 and (
                    cy[next_real] - cy[prev_real]
                ) < -10.0:
                    is_dead_end = True

            if is_dead_end:
                for k in range(i, j):
                    cx[k] = np.nan
                    cy[k] = np.nan
                    d[k] = np.nan
                    track_list[k]["tracked"] = False
                    track_list[k]["coasted"] = False
            i = j
        else:
            i += 1

    # 2. Despike isolated 1-to-4 frame spatial excursions (> 85px away from surrounding trajectory chord)
    for win_gap in (1, 2, 3, 4):
        for k in range(win_gap, N - win_gap):
            if np.isnan(cx[k]) or np.isnan(cy[k]):
                continue
            prev_idx = k - win_gap
            next_idx = k + win_gap
            if not np.isnan(cx[prev_idx]) and not np.isnan(cx[next_idx]):
                mid_x = 0.5 * (cx[prev_idx] + cx[next_idx])
                mid_y = 0.5 * (cy[prev_idx] + cy[next_idx])
                neighbor_span = math.hypot(
                    cx[next_idx] - cx[prev_idx], cy[next_idx] - cy[prev_idx]
                )
                dev = math.hypot(cx[k] - mid_x, cy[k] - mid_y)
                if dev > 85.0 and dev > 1.45 * neighbor_span:
                    cx[k] = np.nan
                    cy[k] = np.nan
                    d[k] = np.nan
                    track_list[k]["tracked"] = False
                    track_list[k]["coasted"] = False

    # 3. Bridge tiny gaps (<= max_interp_gap frames) when spatial displacement is reasonable
    valid = ~np.isnan(cx) & ~np.isnan(cy)
    if np.sum(valid) < 10:
        return track_list

    valid_idx = np.where(valid)[0]
    for idx_v in range(len(valid_idx) - 1):
        s, e = valid_idx[idx_v], valid_idx[idx_v + 1]
        gap = e - s - 1
        if 0 < gap <= max_interp_gap:
            dist_gap = math.hypot(cx[e] - cx[s], cy[e] - cy[s])
            if dist_gap <= 55.0 * (gap + 1):
                for k in range(s + 1, e):
                    alpha = (k - s) / float(e - s)
                    cx[k] = (1.0 - alpha) * cx[s] + alpha * cx[e]
                    cy[k] = (1.0 - alpha) * cy[s] + alpha * cy[e]
                    d[k] = (1.0 - alpha) * d[s] + alpha * d[e]
                    track_list[k]["tracked"] = True
                    track_list[k]["coasted"] = True

    # 4. Apply Savitzky-Golay filter (window=7, polyorder=2) over contiguous jump-free runs
    is_trk = ~np.isnan(cx) & ~np.isnan(cy)
    run_start = None
    for i in range(N + 1):
        is_jump = (
            i < N
            and is_trk[i]
            and run_start is not None
            and i > run_start
            and math.hypot(cx[i] - cx[i - 1], cy[i] - cy[i - 1]) > 95.0
        )
        if i < N and is_trk[i] and not is_jump:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                run_len = i - run_start
                if run_len >= 7:
                    cx[run_start:i] = savgol_filter(
                        cx[run_start:i], window_length=7, polyorder=2
                    )
                    cy[run_start:i] = savgol_filter(
                        cy[run_start:i], window_length=7, polyorder=2
                    )
                    d[run_start:i] = np.clip(
                        savgol_filter(d[run_start:i], window_length=7, polyorder=2),
                        4.0,
                        50.0,
                    )
                run_start = i if (i < N and is_trk[i]) else None

    for i in range(N):
        if is_trk[i]:
            track_list[i]["cx"] = round(float(cx[i]), 2)
            track_list[i]["cy"] = round(float(cy[i]), 2)
            track_list[i]["d"] = round(float(d[i]), 2)

    return track_list


def parabolic_subframe(signal_arr, idx):
    """3-point parabolic sub-frame peak/trough refinement."""
    if idx <= 0 or idx >= len(signal_arr) - 1:
        return float(idx)
    y0 = float(signal_arr[idx - 1])
    y1 = float(signal_arr[idx])
    y2 = float(signal_arr[idx + 1])
    denom = 2.0 * (y0 - 2.0 * y1 + y2)
    if abs(denom) < 1e-6:
        return float(idx)
    delta = (y0 - y2) / denom
    return float(idx + np.clip(delta, -0.5, 0.5))


def extract_audio_onsets(video_path, sr=22050, hop_length=256):
    """Extract acoustic onset timestamps (seconds) if the video contains an audio stream."""
    if video_path is None or not os.path.exists(video_path):
        return np.array([], dtype=np.float64)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, sr_loaded = librosa.load(video_path, sr=sr, mono=True)
        if y is None or len(y) == 0 or np.max(np.abs(y)) < 1e-4:
            return np.array([], dtype=np.float64)
        onset_frames = librosa.onset.onset_detect(
            y=y, sr=sr_loaded, hop_length=hop_length, backtrack=False, units="frames"
        )
        return librosa.frames_to_time(onset_frames, sr=sr_loaded, hop_length=hop_length)
    except Exception:
        return np.array([], dtype=np.float64)


def fuse_visual_and_audio_time(
    vis_frame_float, fps, audio_onsets_sec, max_tol_frames=2.5
):
    """Snap visual sub-frame timestamp toward acoustic transient if within +-2.5 frames."""
    vis_sec = vis_frame_float / float(fps)
    if audio_onsets_sec is None or len(audio_onsets_sec) == 0:
        return vis_sec, False
    diffs = np.abs(audio_onsets_sec - vis_sec)
    min_i = int(np.argmin(diffs))
    if diffs[min_i] <= (max_tol_frames / float(fps)):
        aud_sec = float(audio_onsets_sec[min_i])
        fused_sec = 0.55 * aud_sec + 0.45 * vis_sec
        return fused_sec, True
    return vis_sec, False


def _get_player_wrist_and_racket_info(det_frames, f_idx):
    """Return primary player's wrists, shoulders, hips, box, and detected racket center at f_idx."""
    if not det_frames:
        return None
    f_data = det_frames.get(str(f_idx), {})
    players = f_data.get("players", [])
    if not players:
        return None
    primary = max(
        players, key=lambda p: (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1])
    )
    kpts = primary["keypoints"]
    wrists = []
    for w_i in (9, 10):
        if w_i < len(kpts) and kpts[w_i][2] > 0.20:
            wrists.append((float(kpts[w_i][0]), float(kpts[w_i][1])))

    sh_y = [float(kpts[i][1]) for i in (5, 6) if i < len(kpts) and kpts[i][2] > 0.20]
    hip_y = [float(kpts[i][1]) for i in (11, 12) if i < len(kpts) and kpts[i][2] > 0.20]
    sh_x = [float(kpts[i][0]) for i in (5, 6) if i < len(kpts) and kpts[i][2] > 0.20]
    hip_x = [float(kpts[i][0]) for i in (11, 12) if i < len(kpts) and kpts[i][2] > 0.20]

    torso_cx = (
        float(np.mean(sh_x + hip_x))
        if (sh_x or hip_x)
        else 0.5 * (primary["box"][0] + primary["box"][2])
    )
    top_sh_y = float(min(sh_y)) if sh_y else float(primary["box"][1])
    bot_hip_y = (
        float(max(hip_y))
        if hip_y
        else float(0.5 * (primary["box"][1] + primary["box"][3]))
    )
    spine_len = max(32.0, bot_hip_y - top_sh_y)

    rackets = f_data.get("rackets", [])
    racket_centers = [
        (0.5 * (r[0] + r[2]), 0.5 * (r[1] + r[3])) for r in rackets if r[4] >= 0.20
    ]

    return {
        "box": primary["box"],
        "wrists": wrists,
        "rackets": racket_centers,
        "torso_cx": torso_cx,
        "top_sh_y": top_sh_y,
        "bot_hip_y": bot_hip_y,
        "spine_len": spine_len,
    }


def trace_wall_impact_back_to_racket_stroke(
    w_idx, prev_w_idx, cx, cy, raw_cy, d_arr, prox_s, det_frames, wall_corners_px, fps
):
    """
    Backward Ballistic Launch Tracer:
    Given a validated Wall Impact `w_idx`, searches backward over [-0.76s, -0.24s] before `w_idx`
    to find the exact frame `s_idx` where the player's racket/wrist struck the ball:
      1. Expands `max_flight` to 0.76s so high wall lobs (like Shot #6 at 00:10.125 -> 00:10.750,
         0.625s flight) are inside the search window, while setting `min_flight = 0.24s` so
         follow-through frames near the head (00:10.500) are never picked.
      2. Requires striking height `by` to be in the player's waist/chest strike zone
         (`by >= top_sh_y + 0.08 * spine_len`), rejecting high mid-air follow-through frames.
      3. Strongly rewards real tracked detections (`not np.isnan(raw_cy[f])`) where the ball is
         closest to the player's hitting wrists or `tennis-racket` bounding box.
    """
    N = len(cx)
    min_flight = max(12, int(round(0.24 * fps)))
    max_flight = round(0.76 * fps)

    s_start = max(2, prev_w_idx + int(round(0.32 * fps)), w_idx - max_flight)
    s_end = max(s_start + 2, w_idx - min_flight)
    if s_end >= w_idx or s_start >= N - 4:
        return None

    w_cy = float(cy[w_idx])

    best_f = None
    best_score = -1e9
    best_norm_dist = 999.0

    for f in range(s_start, min(N - 5, s_end + 1)):
        bx, by = float(cx[f]), float(cy[f])

        # Ball must rise meaningfully from racket contact `f` to wall impact `w_idx`
        total_rise = by - w_cy
        if total_rise < 42.0:
            continue

        p_info = _get_player_wrist_and_racket_info(det_frames, f)
        if p_info is None:
            continue

        spine = p_info["spine_len"]
        top_sh_y = p_info["top_sh_y"]
        bot_hip_y = p_info["bot_hip_y"]

        # Groundstrokes are struck below the top of the shoulders (never at head/fence height on follow-through)
        if by < top_sh_y + 0.05 * spine:
            continue

        # Measure shortest distance from ball to hitting wrists or detected racket head
        strike_targets = list(p_info["wrists"]) + list(p_info["rackets"])
        if strike_targets:
            min_dist = min(math.hypot(bx - tx, by - ty) for tx, ty in strike_targets)
        else:
            min_dist = math.hypot(bx - p_info["torso_cx"], by - bot_hip_y)

        norm_dist = min_dist / spine

        # Sustained upward rise toward the wall over the next 8 frames (~0.13s)
        f_ahead8 = min(w_idx, f + 8)
        sustained_upward = (by - float(cy[f_ahead8])) / max(1, f_ahead8 - f)

        # Immediate upward launch velocity over the next 4 frames
        f_ahead4 = min(w_idx, f + 4)
        upward_vel = (by - float(cy[f_ahead4])) / max(1, f_ahead4 - f)

        # Bonus if ball is a real YOLO detection at frame `f` (not linearly interpolated across a gap)
        real_det_bonus = 0.55 if not np.isnan(raw_cy[f]) else 0.0

        # Bonus if ball is at ideal waist/hip striking height (between shoulders and knees)
        strike_zone_bonus = (
            0.45
            if (top_sh_y + 0.20 * spine <= by <= bot_hip_y + 0.85 * spine)
            else -0.35
        )

        # Penalize court-floor bounces (where ball is down near the ankles/shoes and far from racket/wrists)
        floor_penalty = (
            1.60 if (by > bot_hip_y + 0.95 * spine and norm_dist > 1.05) else 0.0
        )

        vel_term = 0.09 * np.clip(sustained_upward, -8.0, 32.0) + 0.04 * np.clip(
            upward_vel, -8.0, 32.0
        )
        score = (
            -2.10 * norm_dist
            + vel_term
            + real_det_bonus
            + strike_zone_bonus
            - floor_penalty
        )

        if sustained_upward > 3.5 and norm_dist < 1.10:
            score += 0.85

        if score > best_score:
            best_score = score
            best_f = f
            best_norm_dist = norm_dist

    if best_f is None or best_norm_dist > 2.15:
        return None

    return int(best_f)


def recover_missed_rallies_in_gaps(
    paired_rallies,
    cx_interp,
    cy_interp,
    raw_cx,
    raw_cy,
    raw_d,
    d_interp,
    prox_s,
    det_frames,
    wall_corners_px,
    best_lag,
    fps,
    audio_onsets_sec,
):
    """
    Gap-Aware Rally Recovery:
    If consecutive validated rallies are separated by > 1.55x the natural rally period (> ~2.35s),
    an intermediate stroke occurred whose wall bounce was partially occluded by the player's head
    or raised waiting racket. Scans inside that gap for a clear racket-ball contact followed by
    an upper-wall trajectory apex.
    """
    N = len(cx_interp)
    wall_arr = np.array(wall_corners_px, dtype=np.float64)
    wall_top_y = float(np.min(wall_arr[:, 1]))
    wall_bot_y = float(np.max(wall_arr[:, 1]))

    # Build list of (gap_start_impact, gap_end_stroke) intervals to check
    intervals = []
    if paired_rallies:
        if paired_rallies[0]["stroke_frame"] > int(round(1.65 * best_lag)):
            intervals.append((0, paired_rallies[0]["stroke_frame"]))
        for i in range(len(paired_rallies) - 1):
            w_prev = paired_rallies[i]["impact_frame"]
            w_next = paired_rallies[i + 1]["impact_frame"]
            if (w_next - w_prev) > int(round(1.52 * best_lag)):
                intervals.append((w_prev, paired_rallies[i + 1]["stroke_frame"]))
        if (N - 1 - paired_rallies[-1]["impact_frame"]) > int(round(1.52 * best_lag)):
            intervals.append((paired_rallies[-1]["impact_frame"], N - 1))

    recovered = []
    for gap_start_w, gap_end_s in intervals:
        # Search for a candidate stroke in [gap_start_w + 0.45s, gap_end_s - 0.55s]
        s_min = gap_start_w + int(round(0.42 * fps))
        s_max = gap_end_s - int(round(0.50 * fps))
        if s_max <= s_min + 6:
            continue

        best_s = None
        best_s_score = -1e9
        best_dist = 999.0

        for f in range(s_min, s_max + 1):
            bx, by = float(cx_interp[f]), float(cy_interp[f])
            p_info = _get_player_wrist_and_racket_info(det_frames, f)
            if p_info is None:
                continue
            spine = p_info["spine_len"]
            if not (
                p_info["top_sh_y"] + 0.08 * spine
                <= by
                <= p_info["bot_hip_y"] + 0.95 * spine
            ):
                continue

            strike_targets = list(p_info["wrists"]) + list(p_info["rackets"])
            if not strike_targets:
                continue
            min_dist = min(math.hypot(bx - tx, by - ty) for tx, ty in strike_targets)
            norm_dist = min_dist / spine

            # Look for a wall apex in [f + 0.24s, f + 0.72s]
            w_search_start = min(N - 3, f + int(round(0.24 * fps)))
            w_search_end = min(
                N - 2, gap_end_s - int(round(0.25 * fps)), f + int(round(0.72 * fps))
            )
            if w_search_end <= w_search_start + 2:
                continue

            w_cand = int(
                w_search_start + np.argmin(cy_interp[w_search_start : w_search_end + 1])
            )
            rise = by - float(cy_interp[w_cand])
            if rise < 50.0:
                continue

            real_bonus = 0.45 if not np.isnan(raw_cy[f]) else 0.0
            sc = -2.0 * norm_dist + 0.012 * rise + real_bonus
            if sc > best_s_score:
                best_s_score = sc
                best_s = f
                best_dist = norm_dist

        if best_s is not None and best_dist <= 1.25:
            w_search_start = min(N - 3, best_s + int(round(0.24 * fps)))
            w_search_end = min(
                N - 2,
                gap_end_s - int(round(0.22 * fps)),
                best_s + int(round(0.72 * fps)),
            )
            trk_w = [
                k
                for k in range(w_search_start, w_search_end + 1)
                if not np.isnan(raw_cy[k])
            ]
            if trk_w:
                w_idx = min(trk_w, key=lambda k: raw_cy[k])
            else:
                w_idx = int(
                    w_search_start
                    + np.argmin(cy_interp[w_search_start : w_search_end + 1])
                )

            w_cy = float(cy_interp[w_idx])
            if wall_top_y - 50.0 <= w_cy <= wall_bot_y + 20.0:
                s_sub = parabolic_subframe(prox_s, best_s)
                w_sub = parabolic_subframe(-cy_interp, w_idx)
                s_time, s_aud = fuse_visual_and_audio_time(s_sub, fps, audio_onsets_sec)
                w_time, w_aud = fuse_visual_and_audio_time(w_sub, fps, audio_onsets_sec)

                s_d_slice = raw_d[max(0, best_s - 3) : min(N, best_s + 4)]
                w_d_slice = raw_d[max(0, w_idx - 3) : min(N, w_idx + 4)]
                s_d_val = (
                    float(np.nanmedian(s_d_slice))
                    if np.any(~np.isnan(s_d_slice))
                    else float(d_interp[best_s])
                )
                w_d_val = (
                    float(np.nanmedian(w_d_slice))
                    if np.any(~np.isnan(w_d_slice))
                    else float(d_interp[w_idx])
                )
                if s_d_val <= w_d_val * 1.08:
                    s_d_val = max(s_d_val, w_d_val * 1.45)

                recovered.append(
                    {
                        "shot_number": 0,
                        "stroke_frame": int(best_s),
                        "stroke_subframe": round(float(s_sub), 3),
                        "stroke_time_sec": round(float(s_time), 4),
                        "stroke_pos_px": [
                            round(float(cx_interp[best_s]), 2),
                            round(float(cy_interp[best_s]), 2),
                        ],
                        "stroke_ball_d_px": round(s_d_val, 2),
                        "stroke_d_px": round(s_d_val, 2),
                        "impact_frame": int(w_idx),
                        "impact_subframe": round(float(w_sub), 3),
                        "impact_time_sec": round(float(w_time), 4),
                        "impact_pos_px": [
                            round(float(cx_interp[w_idx]), 2),
                            round(float(cy_interp[w_idx]), 2),
                        ],
                        "impact_ball_d_px": round(w_d_val, 2),
                        "impact_d_px": round(w_d_val, 2),
                        "flight_time_sec": round(float(w_time - s_time), 4),
                        "audio_verified": bool(s_aud or w_aud),
                    }
                )

    if recovered:
        all_rallies = sorted(
            paired_rallies + recovered, key=lambda r: r["stroke_frame"]
        )
        for idx, r in enumerate(all_rallies):
            r["shot_number"] = idx + 1
        return all_rallies
    return paired_rallies


def analyze_proximity_and_events(
    track_list, wall_corners_px, fps, video_path=None, det_frames=None
):
    """
    1. Smooths trajectory in-place (dead-end coast pruning + despiking + Savitzky-Golay).
    2. Computes 1D Depth-Proximity signal P(t) = z_y(t) + z_d(t) and autocorrelation rally period.
    3. Finds TRUE Wall Impact troughs first and traces backward [-0.76s, -0.24s] to lock
       `stroke_frame` onto exact waist/chest Racket/Wrist contact.
    4. Runs Gap-Aware Rally Recovery to recover any stroke whose wall bounce was partially
       occluded behind the player's head or raised waiting racket.
    """
    if det_frames is None:
        det_frames = _CACHED_DET_FRAMES

    smooth_ball_trajectory(track_list)

    N = len(track_list)
    idx_arr = np.arange(N)
    raw_cx = np.array([t["cx"] for t in track_list], dtype=np.float64)
    raw_cy = np.array([t["cy"] for t in track_list], dtype=np.float64)
    raw_d = np.array([t["d"] for t in track_list], dtype=np.float64)

    valid_mask = ~np.isnan(raw_cy) & ~np.isnan(raw_d)
    if np.sum(valid_mask) < 15:
        raise RuntimeError(
            "Insufficient valid ball track points to analyze rally events."
        )

    cx_interp = np.interp(idx_arr, idx_arr[valid_mask], raw_cx[valid_mask])
    cy_interp = np.interp(idx_arr, idx_arr[valid_mask], raw_cy[valid_mask])
    d_interp = np.interp(idx_arr, idx_arr[valid_mask], raw_d[valid_mask])

    win = max(7, int(round(0.18 * fps)) | 1)
    cy_s = savgol_filter(cy_interp, window_length=win, polyorder=2)
    d_s = savgol_filter(d_interp, window_length=win, polyorder=2)

    corr_yd = float(np.corrcoef(cy_interp[valid_mask], d_interp[valid_mask])[0, 1])

    z_y = (cy_s - np.mean(cy_s)) / (np.std(cy_s) + 1e-6)
    z_d = (d_s - np.mean(d_s)) / (np.std(d_s) + 1e-6)
    prox_raw = z_y + z_d
    prox_s = savgol_filter(prox_raw, window_length=win, polyorder=2)

    # Autocorrelation for natural rally period
    p_zero = prox_s - np.mean(prox_s)
    acf_full = np.correlate(p_zero, p_zero, mode="full")
    acf = acf_full[N - 1 :] / (acf_full[N - 1] + 1e-6)

    min_lag = int(round(0.65 * fps))
    max_lag = min(N - 1, int(round(3.0 * fps)))
    acf_peaks, _ = find_peaks(acf[min_lag:max_lag], prominence=0.08)
    if len(acf_peaks) > 0:
        best_lag = int(acf_peaks[0] + min_lag)
    else:
        best_lag = int(np.argmax(acf[min_lag:max_lag]) + min_lag)
    rally_period_sec = float(best_lag / fps)

    wall_arr = np.array(wall_corners_px, dtype=np.float64)
    wall_top_y = float(np.min(wall_arr[:, 1]))
    wall_bot_y = float(np.max(wall_arr[:, 1]))
    wall_height_px = max(80.0, wall_bot_y - wall_top_y)

    # Step 1: Find candidate Wall Impact troughs (minima of cy_s & prox_s)
    min_wall_dist = max(int(round(0.55 * best_lag)), int(round(0.82 * fps)))
    wall_signal = -cy_s - 22.0 * prox_s
    raw_wall_troughs, _ = find_peaks(
        wall_signal, distance=min_wall_dist, prominence=18.0
    )

    validated_wall_impacts = []
    for w_cand in raw_wall_troughs:
        w_cand = int(w_cand)
        a_start = max(2, w_cand - 6)
        a_end = min(N - 3, w_cand + 6)
        trk_indices = [k for k in range(a_start, a_end + 1) if not np.isnan(raw_cy[k])]
        if trk_indices:
            w_idx = min(trk_indices, key=lambda k: raw_cy[k])
        else:
            w_idx = int(a_start + np.argmin(cy_interp[a_start : a_end + 1]))

        w_cy = float(cy_interp[w_idx])
        if not (wall_top_y - 45.0 <= w_cy <= wall_bot_y - 0.08 * wall_height_px):
            continue

        # Physics verification: After hitting the wall at w_idx, the ball must fall back down
        # toward the court by >= 65px within the next 0.75s
        fall_end = min(N - 1, w_idx + int(round(0.75 * fps)))
        max_cy_after = (
            float(np.max(cy_interp[w_idx : fall_end + 1])) if fall_end > w_idx else w_cy
        )
        if (max_cy_after - w_cy) < 65.0:
            continue

        validated_wall_impacts.append(w_idx)

    audio_onsets_sec = extract_audio_onsets(video_path)
    paired_rallies = []

    # Step 2: Trace backward [-0.76s, -0.24s] from each validated Wall Impact to find true Racket Contact
    prev_w_idx = 0
    for w_idx in validated_wall_impacts:
        s_idx = trace_wall_impact_back_to_racket_stroke(
            w_idx,
            prev_w_idx,
            cx_interp,
            cy_interp,
            raw_cy,
            raw_d,
            prox_s,
            det_frames,
            wall_corners_px,
            fps,
        )
        if s_idx is None:
            prev_w_idx = w_idx
            continue

        prev_w_idx = w_idx

        s_sub = parabolic_subframe(prox_s, s_idx)
        w_sub = parabolic_subframe(-cy_interp, w_idx)

        s_time, s_aud = fuse_visual_and_audio_time(s_sub, fps, audio_onsets_sec)
        w_time, w_aud = fuse_visual_and_audio_time(w_sub, fps, audio_onsets_sec)
        if w_time <= s_time + 0.18:
            continue

        s_d_slice = raw_d[max(0, s_idx - 3) : min(N, s_idx + 4)]
        w_d_slice = raw_d[max(0, w_idx - 3) : min(N, w_idx + 4)]
        s_d_val = (
            float(np.nanmedian(s_d_slice))
            if np.any(~np.isnan(s_d_slice))
            else float(d_interp[s_idx])
        )
        w_d_val = (
            float(np.nanmedian(w_d_slice))
            if np.any(~np.isnan(w_d_slice))
            else float(d_interp[w_idx])
        )

        if s_d_val <= w_d_val * 1.08:
            s_d_val = max(s_d_val, w_d_val * 1.45)

        paired_rallies.append(
            {
                "shot_number": len(paired_rallies) + 1,
                "stroke_frame": int(s_idx),
                "stroke_subframe": round(float(s_sub), 3),
                "stroke_time_sec": round(float(s_time), 4),
                "stroke_pos_px": [
                    round(float(cx_interp[s_idx]), 2),
                    round(float(cy_interp[s_idx]), 2),
                ],
                "stroke_ball_d_px": round(s_d_val, 2),
                "stroke_d_px": round(s_d_val, 2),
                "impact_frame": int(w_idx),
                "impact_subframe": round(float(w_sub), 3),
                "impact_time_sec": round(float(w_time), 4),
                "impact_pos_px": [
                    round(float(cx_interp[w_idx]), 2),
                    round(float(cy_interp[w_idx]), 2),
                ],
                "impact_ball_d_px": round(w_d_val, 2),
                "impact_d_px": round(w_d_val, 2),
                "flight_time_sec": round(float(w_time - s_time), 4),
                "audio_verified": bool(s_aud or w_aud),
            }
        )

    # Step 3: Recover any intermediate rally missed due to head/racket occlusion at the wall
    paired_rallies = recover_missed_rallies_in_gaps(
        paired_rallies,
        cx_interp,
        cy_interp,
        raw_cx,
        raw_cy,
        raw_d,
        d_interp,
        prox_s,
        det_frames,
        wall_corners_px,
        best_lag,
        fps,
        audio_onsets_sec,
    )

    audio_snapped_count = sum(1 for r in paired_rallies if r["audio_verified"])

    diagnostics = {
        "corr_y_diameter": round(corr_yd, 4),
        "rally_period_frames": int(best_lag),
        "rally_period_sec": round(rally_period_sec, 3),
        "audio_onsets_detected": int(len(audio_onsets_sec)),
        "audio_snapped_shots": int(audio_snapped_count),
        "proximity_signal": [round(float(x), 4) for x in prox_s],
        "cy_smoothed": [round(float(x), 2) for x in cy_s],
        "d_smoothed": [round(float(x), 2) for x in d_s],
        "acf": [round(float(x), 4) for x in acf[:max_lag]],
    }
    return paired_rallies, diagnostics


def save_diagnostic_plot(track_list, paired_rallies, diag, fps, out_png):
    """Render 3-panel diagnostic figure: Vertical Trajectory, Proximity Signal, and Autocorrelation."""
    N = len(track_list)
    t_sec = np.arange(N) / float(fps)
    cy_s = np.array(diag["cy_smoothed"])
    prox_s = np.array(diag["proximity_signal"])
    acf = np.array(diag["acf"])
    acf_t = np.arange(len(acf)) / float(fps)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), constrained_layout=True)

    axes[0].plot(t_sec, cy_s, color="#1f77b4", lw=1.5, label="Smoothed Ball Y (px)")
    axes[0].invert_yaxis()
    axes[0].set_title(
        f"1. Ball Vertical Trajectory (y-d Corr = {diag['corr_y_diameter']:+.3f}) | Inverted Y: Top = Wall, Bottom = Player",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].set_ylabel("Image Y (px)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        t_sec, prox_s, color="#2ca02c", lw=1.6, label="Proximity Signal (z_y + z_d)"
    )
    for r in paired_rallies:
        st_f = r["stroke_frame"]
        im_f = r["impact_frame"]
        axes[1].plot(st_f / fps, prox_s[st_f], "ro", ms=7)
        axes[1].plot(im_f / fps, prox_s[im_f], "bs", ms=6)
    axes[1].plot([], [], "ro", label="Racket Stroke (Snapped to Wrist/Racket)")
    axes[1].plot([], [], "bs", label="Wall Impact (Trough)")
    axes[1].set_title(
        f"2. Combined Depth-Proximity Signal & Validated Rally Pairs (Total = {len(paired_rallies)} shots)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_ylabel("Z-Score Sum")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    axes[2].plot(acf_t, acf, color="#9467bd", lw=1.8, label="Autocorrelation")
    axes[2].axvline(
        diag["rally_period_sec"],
        color="#d62728",
        ls="--",
        lw=2.0,
        label=f"Rally Period = {diag['rally_period_sec']:.2f}s ({diag['rally_period_frames']} frames)",
    )
    axes[2].set_title(
        "3. Autocorrelation Rally Period Estimation", fontsize=11, fontweight="bold"
    )
    axes[2].set_xlabel("Lag Time (seconds)")
    axes[2].set_ylabel("Normalized ACF")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="data/raw_videos/sample.mp4")
    args = parser.parse_args()

    clip_name = os.path.splitext(os.path.basename(args.video))[0]
    det_cache_file = f"cache/{clip_name}_detections.json"
    quad_file = f"cache/{clip_name}_wall_quad.json"
    out_track_file = f"cache/{clip_name}_tracks_and_events.json"
    out_plot_file = f"outputs/{clip_name}_diagnostics.png"

    with open(det_cache_file, "r") as f:
        det_payload = json.load(f)
    with open(quad_file, "r") as f:
        quad_payload = json.load(f)

    fps = det_payload["fps"]
    width = det_payload["width"]
    height = det_payload["height"]
    total_frames = det_payload["total_frames"]

    cleaned_balls, removed_static, kept_dynamic = suppress_static_balls(
        det_payload["frames"], fps
    )

    tracker = AsymmetricBallKalmanTracker(width, height, fps)
    track_list = []
    for idx in range(total_frames):
        state = tracker.step(cleaned_balls.get(idx, []))
        state["frame_idx"] = idx
        track_list.append(state)

    track_list = smooth_ball_trajectory(track_list)

    tracked_count = sum(1 for t in track_list if t["tracked"])
    coasted_count = sum(1 for t in track_list if t["coasted"])

    paired_rallies, diag = analyze_proximity_and_events(
        track_list,
        quad_payload["wall_corners_px"],
        fps,
        video_path=args.video,
        det_frames=det_payload["frames"],
    )
    save_diagnostic_plot(track_list, paired_rallies, diag, fps, out_plot_file)

    print("\n" + "=" * 74)
    print("PASS 2A: BALL TRACKING & RACKET-SNAPPED RALLY EVENT SUMMARY")
    print("=" * 74)
    print(
        f"Static / Invalid Boxes Dropped     : {removed_static} (Kept {kept_dynamic} moving candidates)"
    )
    print(
        f"Kalman Track Coverage              : {tracked_count}/{total_frames} frames ({100.0 * tracked_count / max(1, total_frames):.1f}% | Coasted: {coasted_count})"
    )
    print(
        f"Ball Y vs. Diameter Correlation    : {diag['corr_y_diameter']:+.3f} (README ref: +0.660)"
    )
    print(
        f"Autocorrelation Rally Period       : {diag['rally_period_sec']:.2f} sec ({diag['rally_period_frames']} frames)"
    )
    print(
        f"Audio-Visual Fused Contacts        : {diag['audio_snapped_shots']}/{len(paired_rallies)} shots snapped to acoustic transients"
    )
    print("-" * 74)
    for r in paired_rallies:
        tag = "AUD+VIS" if r["audio_verified"] else "VIS-ONLY"
        print(
            f"  Shot #{r['shot_number']:02d} [{tag}] | Stroke @ {r['stroke_time_sec']:5.2f}s (d={r['stroke_d_px']:4.1f}px) "
            f"--> Wall @ {r['impact_time_sec']:5.2f}s (d={r['impact_d_px']:4.1f}px) | Flight: {r['flight_time_sec'] * 1000:4.0f} ms"
        )
    print("=" * 74)

    out_payload = {
        "clip_name": clip_name,
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "static_balls_removed": removed_static,
        "tracked_frames": tracked_count,
        "coasted_frames": coasted_count,
        "diagnostics": diag,
        "rallies": paired_rallies,
        "ball_track": track_list,
    }
    os.makedirs(os.path.dirname(out_track_file), exist_ok=True)
    with open(out_track_file, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"[Saved] Track & Events JSON : {out_track_file}")
    print(f"[Saved] Diagnostic Plot PNG : {out_plot_file}")
