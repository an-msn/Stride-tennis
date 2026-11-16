import os
import json
import csv
import math
import argparse
import numpy as np
import cv2

BALL_DIAMETER_M = 0.067  # Standard ITF tennis ball diameter: 6.7 cm (Step 7)
ANTHRO_SPINE_LEN_M = 0.52  # Standard adult shoulder-midpoint to hip-midpoint length (m)


def is_valid_num(val):
    return val is not None and not (
        isinstance(val, float) and (math.isnan(val) or math.isinf(val))
    )


def project_to_wall_square(pt_px, H_wall):
    """Map image (u, v) coordinate onto the normalized [0, 1] x [0, 1] wall target."""
    vec = np.array([[[float(pt_px[0]), float(pt_px[1])]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(vec, np.array(H_wall, dtype=np.float64))[0, 0]
    return [round(float(dst[0]), 3), round(float(dst[1]), 3)]


def filter_valid_rallies(rallies, H_wall=None):
    """
    Step 6 Rule 1 + Homography Wall Gate:
    1. A ball at the racket must be physically larger in image space than when it
       reaches the wall (d_stroke > d_wall). Rejects ground-bounce or mid-air artifacts.
    2. If H_wall is provided, rejects extreme non-wall impacts (e.g., high fence hits).
    """
    valid = []
    dropped = 0
    for r in rallies:
        d_s = r.get("stroke_ball_d_px", r.get("stroke_d_px", 22.0))
        d_w = r.get("impact_ball_d_px", r.get("impact_d_px", 11.0))
        if d_s <= d_w * 1.05:
            dropped += 1
            continue

        if H_wall is not None:
            uv = project_to_wall_square(r["impact_pos_px"], H_wall)
            if not (-0.45 <= uv[0] <= 1.45 and -0.45 <= uv[1] <= 1.45):
                dropped += 1
                continue

        r_copy = dict(r)
        r_copy["stroke_ball_d_px"] = d_s
        r_copy["impact_ball_d_px"] = d_w
        r_copy["shot_number"] = len(valid) + 1
        valid.append(r_copy)

    if not valid and rallies:
        for idx, r in enumerate(rallies):
            r_copy = dict(r)
            r_copy["stroke_ball_d_px"] = r.get(
                "stroke_ball_d_px", r.get("stroke_d_px", 22.0)
            )
            r_copy["impact_ball_d_px"] = r.get(
                "impact_ball_d_px", r.get("impact_d_px", 11.0)
            )
            r_copy["shot_number"] = idx + 1
            valid.append(r_copy)

    return valid, dropped


def extract_stroke_depth_cues(stroke_frame, det_frames):
    """
    Zero-New-Model Geometric Depth Extractor:
    Scans a [-6, +2] frame window around `stroke_frame` to extract two view-invariant
    monocular depth proxies from the cached YOLO-pose keypoints:
      1. `spine_len_px`: 2D torso spine length (shoulder midpoint to hip midpoint).
         Invariant to horizontal yaw rotation (unit turn); scales as 1 / Z_player.
      2. `foot_y_px`: Ground-plane contact Y coordinate of the player's ankles (kp 15, 16)
         or lower bounding-box edge. On a flat court plane, (foot_y_px - y_horizon)
         scales as 1 / Z_player.
      3. `box_h_px`: Full player bounding box height for anthropometric cross-checking.
    """
    spine_samples = []
    foot_y_samples = []
    box_h_samples = []

    for f_idx in range(max(0, stroke_frame - 6), stroke_frame + 3):
        players = det_frames.get(str(f_idx), {}).get("players", [])
        if not players:
            continue
        p = max(
            players,
            key=lambda item: (
                (item["box"][2] - item["box"][0]) * (item["box"][3] - item["box"][1])
            ),
        )
        kpts = p["keypoints"]
        p_box = p["box"]
        box_h = float(p_box[3] - p_box[1])
        if box_h > 100.0:
            box_h_samples.append(box_h)

        # 1. Rotation-invariant torso spine length (Shoulders 5,6 -> Hips 11,12)
        has_sh = kpts[5][2] > 0.25 and kpts[6][2] > 0.25
        has_hip = kpts[11][2] > 0.25 and kpts[12][2] > 0.25
        if has_sh and has_hip:
            sh_mx = 0.5 * (float(kpts[5][0]) + float(kpts[6][0]))
            sh_my = 0.5 * (float(kpts[5][1]) + float(kpts[6][1]))
            hip_mx = 0.5 * (float(kpts[11][0]) + float(kpts[12][0]))
            hip_my = 0.5 * (float(kpts[11][1]) + float(kpts[12][1]))
            sp_len = math.hypot(hip_mx - sh_mx, hip_my - sh_my)
            if sp_len >= 28.0:
                spine_samples.append(sp_len)

        # 2. Ground-plane ankle/foot contact Y coordinate (Ankles 15, 16)
        ankle_ys = [
            float(kpts[i][1]) for i in (15, 16) if i < len(kpts) and kpts[i][2] > 0.25
        ]
        if ankle_ys:
            # Use the lower (ground-planted) ankle in image space
            foot_y_samples.append(max(ankle_ys))
        elif box_h > 100.0:
            foot_y_samples.append(float(p_box[3]))

    # Use 70th percentile of spine length in the window to eliminate momentary forward-lean foreshortening
    spine_px = float(np.percentile(spine_samples, 70)) if spine_samples else None
    foot_y_px = float(np.median(foot_y_samples)) if foot_y_samples else None
    box_h_px = float(np.median(box_h_samples)) if box_h_samples else None

    return {
        "spine_px": spine_px,
        "foot_y_px": foot_y_px,
        "box_h_px": box_h_px,
    }


def compute_dynamic_stroke_depths(rallies, det_frames, wall_corners_px, height):
    """
    Tilt-Compensated & Crouch-Decoupled Geometric Depth Estimator:
    1. Projects the player's planted ankle (`foot_y_px`) perpendicular to the bottom edge
       of the 4-corner wall quad (BL -> BR), removing diagonal camera perspective tilt
       when the player runs laterally between the Forehand and Backhand corners.
    2. Damps postural hip-hinge foreshortening on `spine_px` and bounds per-stroke
       depth drift to a realistic court footwork envelope (+-10% around baseline).
    """
    cues_per_shot = [
        extract_stroke_depth_cues(r["stroke_frame"], det_frames) for r in rallies
    ]

    valid_spines = [c["spine_px"] for c in cues_per_shot if is_valid_num(c["spine_px"])]
    valid_d_s = [
        r["stroke_ball_d_px"]
        for r in rallies
        if is_valid_num(r.get("stroke_ball_d_px"))
        and 8.0 <= r["stroke_ball_d_px"] <= 48.0
    ]

    spine_ref = float(np.median(valid_spines)) if valid_spines else 115.0
    d_s_ref = float(np.median(valid_d_s)) if valid_d_s else 22.0

    # Compute wall-base line slope (BL = corner 3, BR = corner 2) to cancel diagonal camera tilt
    if wall_corners_px and len(wall_corners_px) == 4:
        bl = np.array(wall_corners_px[3], dtype=np.float64)
        br = np.array(wall_corners_px[2], dtype=np.float64)
        wall_slope_dy_dx = (br[1] - bl[1]) / max(40.0, br[0] - bl[0])
        wall_slope_dy_dx = float(np.clip(wall_slope_dy_dx, -0.35, 0.35))
        wall_base_mid_x = 0.5 * (bl[0] + br[0])
        wall_base_mid_y = 0.5 * (bl[1] + br[1])
    else:
        wall_slope_dy_dx = 0.0
        wall_base_mid_x = 960.0
        wall_base_mid_y = 0.42 * float(height)

    # Compute tilt-corrected vertical ground distance from the base of the wall to the player's feet
    ground_spans = []
    for r, cue in zip(rallies, cues_per_shot):
        if is_valid_num(cue["foot_y_px"]):
            shot_x = float(r["stroke_pos_px"][0])
            wall_y_at_player_x = wall_base_mid_y + wall_slope_dy_dx * (
                shot_x - wall_base_mid_x
            )
            span = max(60.0, float(cue["foot_y_px"]) - wall_y_at_player_x)
            ground_spans.append(span)
        else:
            ground_spans.append(None)

    valid_spans = [s for s in ground_spans if is_valid_num(s)]
    ref_ground_span = float(np.median(valid_spans)) if valid_spans else 260.0

    alpha_list = []
    for r, cue, g_span in zip(rallies, cues_per_shot, ground_spans):
        # 1. Tilt-corrected ground-plane ankle depth ratio (Primary cue: 55% weight)
        if is_valid_num(g_span):
            r_ground = float(np.clip(ref_ground_span / g_span, 0.85, 1.15))
        else:
            r_ground = 1.0

        # 2. Torso spine pinhole ratio (Secondary cue: 30% weight, damped against hip-hinge)
        if is_valid_num(cue["spine_px"]) and cue["spine_px"] > 20.0:
            r_spine = float(np.clip(spine_ref / cue["spine_px"], 0.86, 1.14))
        else:
            r_spine = r_ground

        # 3. Contact ball diameter ratio (15% weight)
        d_s = r.get("stroke_ball_d_px", d_s_ref)
        if is_valid_num(d_s) and 8.0 <= d_s <= 48.0:
            r_ball = float(np.clip(d_s_ref / d_s, 0.86, 1.14))
        else:
            r_ball = r_ground

        # Blend cues and damp around 1.0 so lever-arm amplification (Z_wall - Z_racket_i) stays physical
        raw_alpha = 0.55 * r_ground + 0.30 * r_spine + 0.15 * r_ball
        alpha_i = float(np.clip(1.0 + 0.55 * (raw_alpha - 1.0), 0.90, 1.10))
        alpha_list.append(alpha_i)

    return alpha_list, cues_per_shot, spine_ref, ref_ground_span


def calibrate_camera(
    rallies, det_frames, wall_distance_m, wall_corners_px=None, height=1080
):
    """
    Step 7 + Drift-Decoupled Focal Length Solver:
    1. Computes per-stroke player depth scale `alpha_i` from tilt-corrected ground-plane ankle
       and torso-spine cues.
    2. Co-normalizes each stroke's ball diameter (`d_stroke_i * alpha_i`) to the reference baseline
       stance before taking the median, eliminating systematic focal-length bias if the player
       drifts forward or backs off during the clip.
    3. Solves camera focal length (f), stationary wall depth (z_wall_m), and per-stroke dynamic
       player-to-wall distances (`Delta_Z_i = z_wall_m - z_racket_i`).
    """
    alpha_list, cues_per_shot, spine_ref, _ = compute_dynamic_stroke_depths(
        rallies, det_frames, wall_corners_px, height
    )

    # Co-normalize stroke ball diameters by alpha_i (since d_i * Z_i = D_ball * f = const)
    stroke_ds_norm = []
    for r, alpha_i in zip(rallies, alpha_list):
        d_s = r["stroke_ball_d_px"]
        if is_valid_num(d_s) and 8.0 <= d_s <= 48.0:
            stroke_ds_norm.append(float(d_s * alpha_i))

    wall_ds = [
        r["impact_ball_d_px"]
        for r in rallies
        if is_valid_num(r["impact_ball_d_px"]) and 4.0 <= r["impact_ball_d_px"] <= 30.0
    ]

    if not stroke_ds_norm or not wall_ds:
        stroke_ds_norm = [
            r["stroke_ball_d_px"]
            for r in rallies
            if is_valid_num(r["stroke_ball_d_px"])
        ]
        wall_ds = [
            r["impact_ball_d_px"]
            for r in rallies
            if is_valid_num(r["impact_ball_d_px"])
        ]
        if not stroke_ds_norm or not wall_ds:
            raise RuntimeError(
                "Insufficient valid ball diameter samples to calibrate camera."
            )

    d_racket_med = float(np.median(stroke_ds_norm))
    d_wall_med = float(np.median(wall_ds))

    if d_wall_med >= d_racket_med:
        d_racket_med = max(d_wall_med * 1.65, d_racket_med)

    inv_diff = (1.0 / d_wall_med) - (1.0 / d_racket_med)
    focal_px = wall_distance_m / (BALL_DIAMETER_M * inv_diff)

    # Reference baseline depth & fixed stationary wall depth
    z_racket_ref_m = (BALL_DIAMETER_M * focal_px) / d_racket_med
    z_wall_m = (BALL_DIAMETER_M * focal_px) / d_wall_med

    # Compute per-stroke dynamic Z_racket_i and dynamic player-to-wall travel distance Delta_Z_i
    dyn_wall_dists = []
    for r, alpha_i, cue in zip(rallies, alpha_list, cues_per_shot):
        z_r_i = float(z_racket_ref_m * alpha_i)
        # Clamp per-stroke player-to-wall distance within physically valid court bounds
        dz_i = float(
            np.clip(
                z_wall_m - z_r_i,
                0.75 * wall_distance_m,
                1.25 * wall_distance_m,
            )
        )
        z_r_i = z_wall_m - dz_i
        r["dynamic_alpha"] = round(alpha_i, 3)
        r["z_racket_stroke_m"] = round(z_r_i, 2)
        r["player_to_wall_dist_m"] = round(dz_i, 2)
        r["spine_len_px"] = (
            round(cue["spine_px"], 1) if is_valid_num(cue["spine_px"]) else None
        )
        dyn_wall_dists.append(dz_i)

    player_heights_px = [
        c["box_h_px"] for c in cues_per_shot if is_valid_num(c["box_h_px"])
    ]

    if player_heights_px:
        med_p_h = float(np.median(player_heights_px))
        z_player_standing_m = round(float((1.75 * focal_px) / med_p_h), 2)
        z_player_crouched_m = round(float((1.38 * focal_px) / med_p_h), 2)
        depth_agreement_pct = round(
            float(
                abs(z_racket_ref_m - z_player_crouched_m)
                / max(1e-6, z_racket_ref_m)
                * 100.0
            ),
            2,
        )
    else:
        z_player_standing_m = None
        z_player_crouched_m = None
        depth_agreement_pct = None

    # Anthropometric spine-based camera-to-player depth check
    z_spine_check_m = (
        round(float((ANTHRO_SPINE_LEN_M * focal_px) / spine_ref), 2)
        if spine_ref > 20.0
        else None
    )

    return {
        "focal_length_px": round(focal_px, 2),
        "d_racket_median_px": round(d_racket_med, 2),
        "d_wall_median_px": round(d_wall_med, 2),
        "z_racket_m": round(z_racket_ref_m, 2),
        "z_wall_m": round(z_wall_m, 2),
        "wall_distance_m": round(wall_distance_m, 2),
        "dynamic_wall_dist_min_m": round(float(np.min(dyn_wall_dists)), 2)
        if dyn_wall_dists
        else round(wall_distance_m, 2),
        "dynamic_wall_dist_max_m": round(float(np.max(dyn_wall_dists)), 2)
        if dyn_wall_dists
        else round(wall_distance_m, 2),
        "spine_ref_px": round(spine_ref, 1),
        "z_spine_anthro_check_m": z_spine_check_m,
        "z_player_standing_check_m": z_player_standing_m,
        "z_player_crouched_check_m": z_player_crouched_m,
        "player_depth_agreement_pct": depth_agreement_pct,
    }


def compute_joint_angle(a, b, c):
    """Compute interior angle (degrees) at joint b given 2D points a-b-c."""
    ba = np.array(a[:2], dtype=np.float64) - np.array(b[:2], dtype=np.float64)
    bc = np.array(c[:2], dtype=np.float64) - np.array(b[:2], dtype=np.float64)
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm < 1e-5:
        return None
    cos_ang = np.clip(np.dot(ba, bc) / norm, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_ang)))


def extract_frame_knee_angle(player_data):
    """Return the active (more flexed) knee angle for a single frame's player keypoints."""
    kpts = player_data["keypoints"]
    angles = []
    if kpts[11][2] > 0.30 and kpts[13][2] > 0.30 and kpts[15][2] > 0.30:
        ang_l = compute_joint_angle(kpts[11], kpts[13], kpts[15])
        if ang_l is not None:
            angles.append(ang_l)
    if kpts[12][2] > 0.30 and kpts[14][2] > 0.30 and kpts[16][2] > 0.30:
        ang_r = compute_joint_angle(kpts[12], kpts[14], kpts[16])
        if ang_r is not None:
            angles.append(ang_r)
    return min(angles) if angles else None


def classify_stroke_and_posture(
    stroke_frame, ball_pos_px, det_frames, fps, handedness="right"
):
    """
    4-Signature Biomechanical Stroke Classifier (Solves Inside-Out Forehands & Diagonal Cameras):
    Combines four physical invariants across the preparation [-10, -1], contact [-2, +1],
    and follow-through [+2, +7] windows:
      1. Preparation & Contact Hitting-Wrist / Racket Side: Where is the dominant wrist (kp 10)
         and racket relative to the torso spine and non-dominant wrist (kp 9) BEFORE follow-through?
      2. Swing Follow-Through Direction (`swing_dir_score`):
         - Right-handed Forehand swings from RIGHT to LEFT across the chest (`x_prep > x_follow`).
         - Right-handed Backhand uncoils from LEFT to RIGHT (`x_prep < x_follow`).
      3. Two-Handed Backhand Coupling vs. One-Handed Forehand Separation:
         - Checks if both wrists are clamped together on the left side during preparation.
      4. Contact Ball Offset relative to the torso spine centerline.
    """
    search_frames = [
        stroke_frame,
        stroke_frame - 1,
        stroke_frame + 1,
        stroke_frame - 2,
        stroke_frame + 2,
    ]
    player_data = None
    rackets = []

    for sf in search_frames:
        f_obj = det_frames.get(str(sf), {})
        if not rackets and f_obj.get("rackets"):
            rackets = f_obj["rackets"]
        if player_data is None and f_obj.get("players"):
            player_data = max(
                f_obj["players"],
                key=lambda p: (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]),
            )

    if player_data is None:
        return {
            "stroke_type": "Forehand",
            "shoulder_mid_px": [None, None],
            "contact_offset_px": None,
            "wrist_offset_px": None,
            "unit_turn_ratio": None,
            "rel_spacing_ratio": None,
            "knee_angle_deg": None,
            "posture_note": "Pose unavailable",
        }

    # COCO 17 keypoints: 5=L_sh, 6=R_sh, 7=L_elb, 8=R_elb, 9=L_wrist, 10=R_wrist, 11=L_hip, 12=R_hip
    kpts = player_data["keypoints"]
    p_box = player_data["box"]
    box_h = max(40.0, p_box[3] - p_box[1])

    l_sh, r_sh = kpts[5], kpts[6]
    l_wr, r_wr = kpts[9], kpts[10]
    l_hip, r_hip = kpts[11], kpts[12]

    has_shoulders = l_sh[2] > 0.25 and r_sh[2] > 0.25
    has_hips = l_hip[2] > 0.25 and r_hip[2] > 0.25

    if has_shoulders:
        sh_mid_x = 0.5 * (l_sh[0] + r_sh[0])
        sh_mid_y = 0.5 * (l_sh[1] + r_sh[1])
        shoulder_span_x = abs(r_sh[0] - l_sh[0])
    else:
        sh_mid_x = 0.5 * (p_box[0] + p_box[2])
        sh_mid_y = p_box[1] + 0.24 * box_h
        shoulder_span_x = 0.35 * (p_box[2] - p_box[0])

    if has_hips:
        hip_mid_x = 0.5 * (l_hip[0] + r_hip[0])
        hip_mid_y = 0.5 * (l_hip[1] + r_hip[1])
        torso_center_x = 0.55 * sh_mid_x + 0.45 * hip_mid_x
    else:
        hip_mid_x = sh_mid_x
        hip_mid_y = p_box[1] + 0.54 * box_h
        torso_center_x = sh_mid_x

    if has_shoulders and has_hips:
        spine_len_px = float(np.hypot(hip_mid_x - sh_mid_x, hip_mid_y - sh_mid_y))
        spine_len_px = max(spine_len_px, 0.22 * box_h)
    else:
        spine_len_px = 0.30 * box_h

    unit_turn_ratio = round(float(shoulder_span_x / max(20.0, spine_len_px)), 2)

    facing_sign = 1.0
    if has_shoulders and has_hips:
        if (r_sh[0] - l_sh[0]) < -25.0 and (r_hip[0] - l_hip[0]) < -18.0:
            facing_sign = -1.0

    is_right_handed = handedness.lower().startswith("r")
    hand_sign = (1.0 if is_right_handed else -1.0) * facing_sign
    dom_wrist_idx = 10 if is_right_handed else 9
    non_wrist_idx = 9 if is_right_handed else 10
    dom_elbow_idx = 8 if is_right_handed else 7

    dom_wrist = r_wr if is_right_handed else l_wr
    wrist_offset_x = (dom_wrist[0] - torso_center_x) if dom_wrist[2] > 0.25 else None

    ball_x = float(ball_pos_px[0])
    ball_offset_x = ball_x - torso_center_x
    ball_rel = hand_sign * (ball_offset_x / max(28.0, spine_len_px))

    # Scan [-12, +7] frames around stroke_frame for preparation, contact, and follow-through kinematics
    load_win = max(8, int(round(0.22 * fps)))
    follow_win = max(5, int(round(0.12 * fps)))
    window_knee_angles = []

    prep_wrist_rels = []  # Dominant wrist X relative to torso in [-10, 0]
    follow_wrist_rels = []  # Dominant wrist X relative to torso in [+2, +7]
    wrist_order_scores = []  # (dom_wrist_x - non_wrist_x) in [-8, 0]: >0 on Forehand, <=0 or coupled on Backhand
    prep_racket_rels = []  # Racket X relative to torso in [-6, +1]

    for f_idx in range(max(0, stroke_frame - load_win), stroke_frame + follow_win + 1):
        f_obj = det_frames.get(str(f_idx), {})
        f_players = f_obj.get("players", [])
        if not f_players:
            continue
        p_curr = max(
            f_players,
            key=lambda p: (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]),
        )
        if f_idx <= stroke_frame + 1:
            k_ang = extract_frame_knee_angle(p_curr)
            if k_ang is not None:
                window_knee_angles.append(k_ang)

        kp_c = p_curr["keypoints"]
        sh_pts = [kp_c[i][:2] for i in (5, 6) if kp_c[i][2] > 0.25]
        hip_pts = [kp_c[i][:2] for i in (11, 12) if kp_c[i][2] > 0.25]
        if not sh_pts or not hip_pts:
            continue

        m_sh = np.mean(sh_pts, axis=0)
        m_hip = np.mean(hip_pts, axis=0)
        t_cx = float(0.55 * m_sh[0] + 0.45 * m_hip[0])
        sp_len = float(max(28.0, np.linalg.norm(m_sh - m_hip)))

        # Racket position during preparation & contact [-6, +1]
        if stroke_frame - 6 <= f_idx <= stroke_frame + 1:
            f_rackets = f_obj.get("rackets", [])
            if f_rackets:
                best_r = max(f_rackets, key=lambda r: r[4])
                r_cx = 0.5 * (best_r[0] + best_r[2])
                prep_racket_rels.append(hand_sign * (r_cx - t_cx) / sp_len)

        # Dominant wrist & elbow during preparation and contact [-10, 0]
        if stroke_frame - 10 <= f_idx <= stroke_frame:
            if kp_c[dom_wrist_idx][2] > 0.25:
                wx = float(kp_c[dom_wrist_idx][0])
                w_rel = hand_sign * (wx - t_cx) / sp_len
                if kp_c[dom_elbow_idx][2] > 0.25:
                    ex = float(kp_c[dom_elbow_idx][0])
                    e_rel = hand_sign * (ex - t_cx) / sp_len
                    w_rel = 0.70 * w_rel + 0.30 * e_rel
                prep_wrist_rels.append(w_rel)

                # Compare dominant wrist vs non-dominant wrist in [-8, 0]
                if f_idx >= stroke_frame - 8 and kp_c[non_wrist_idx][2] > 0.25:
                    nwx = float(kp_c[non_wrist_idx][0])
                    hand_sep = hand_sign * (wx - nwx) / sp_len
                    wrist_gap = abs(wx - nwx) / sp_len
                    mid_w = hand_sign * (0.5 * (wx + nwx) - t_cx) / sp_len
                    # Two-handed backhand: wrists close together on backhand side
                    if wrist_gap < 0.36 and mid_w < 0.0:
                        wrist_order_scores.append(-0.65)
                    else:
                        wrist_order_scores.append(hand_sep)

        # Dominant wrist during follow-through [+2, +follow_win]
        if stroke_frame + 2 <= f_idx <= stroke_frame + follow_win:
            if kp_c[dom_wrist_idx][2] > 0.25:
                wx = float(kp_c[dom_wrist_idx][0])
                follow_wrist_rels.append(hand_sign * (wx - t_cx) / sp_len)

    # Compute the 4 biomechanical signatures:
    if prep_wrist_rels:
        p_arr = np.array(prep_wrist_rels, dtype=np.float64)
        max_fh_ext = float(np.percentile(p_arr, 80))
        min_bh_coil = float(np.percentile(p_arr, 20))
        prep_side_score = 0.55 * float(np.median(p_arr)) + 0.45 * (
            max_fh_ext + min_bh_coil
        )
    else:
        prep_side_score = ball_rel

    if prep_wrist_rels and follow_wrist_rels:
        prep_peak = (
            float(np.percentile(prep_wrist_rels, 75))
            if np.median(prep_wrist_rels) >= 0
            else float(np.percentile(prep_wrist_rels, 25))
        )
        follow_med = float(np.median(follow_wrist_rels))
        swing_dir_score = np.clip(prep_peak - follow_med, -1.2, 1.2)
    else:
        swing_dir_score = 0.0

    hand_order_score = (
        float(np.median(wrist_order_scores)) if wrist_order_scores else prep_side_score
    )

    racket_score = (
        float(np.max(prep_racket_rels))
        if (prep_racket_rels and np.median(prep_racket_rels) >= -0.05)
        else (
            float(np.median(prep_racket_rels)) if prep_racket_rels else prep_side_score
        )
    )

    # Fuse the 4 signatures with Contact-Side Anchor for wide groundstrokes
    contact_side_anchor = 0.55 * ball_rel + 0.45 * racket_score
    if abs(contact_side_anchor) >= 0.35:
        combined_score = (
            0.40 * ball_rel
            + 0.25 * racket_score
            + 0.20 * prep_side_score
            + 0.15 * hand_order_score
        )
    else:
        combined_score = (
            0.32 * prep_side_score
            + 0.24 * hand_order_score
            + 0.20 * swing_dir_score
            + 0.14 * racket_score
            + 0.10 * ball_rel
        )
    stroke_type = "Forehand" if combined_score >= 0.0 else "Backhand"

    fused_offset_x = float(combined_score * spine_len_px * hand_sign)

    if window_knee_angles:
        knee_angle = round(float(np.percentile(window_knee_angles, 15)), 1)
    else:
        knee_angle = None

    rel_ext = abs(ball_offset_x) / max(20.0, spine_len_px)

    if knee_angle is not None and knee_angle > 158.0:
        posture_note = "Bend knees more in prep (stiff legs)"
    elif rel_ext < 0.55:
        posture_note = "Jammed close to body (create spacing)"
    elif rel_ext > 1.55:
        posture_note = "Reaching outside base (move feet)"
    elif knee_angle is not None and knee_angle <= 138.0:
        posture_note = "Strong knee load & unit turn"
    else:
        posture_note = "Good athletic spacing & base"

    return {
        "stroke_type": stroke_type,
        "shoulder_mid_px": [round(float(torso_center_x), 1), round(float(sh_mid_y), 1)],
        "contact_offset_px": round(float(fused_offset_x), 1),
        "wrist_offset_px": round(float(wrist_offset_x), 1)
        if wrist_offset_x is not None
        else None,
        "unit_turn_ratio": unit_turn_ratio,
        "rel_spacing_ratio": round(float(rel_ext), 2),
        "knee_angle_deg": knee_angle,
        "posture_note": posture_note,
    }


def analyze_rallies(
    track_payload, det_payload, quad_payload, wall_distance_m, handedness="right"
):
    raw_rallies = track_payload["rallies"]
    H_wall = quad_payload["homography_to_unit_square"]
    wall_corners_px = quad_payload.get("wall_corners_px", [])
    rallies, dropped_bounces = filter_valid_rallies(raw_rallies, H_wall=H_wall)

    det_frames = det_payload["frames"]
    fps = track_payload["fps"]
    width = track_payload["width"]
    height = track_payload["height"]
    cx_prin, cy_prin = width / 2.0, height / 2.0

    calib = calibrate_camera(
        rallies,
        det_frames,
        wall_distance_m,
        wall_corners_px=wall_corners_px,
        height=height,
    )
    calib["dropped_ground_bounces"] = dropped_bounces
    f_px = calib["focal_length_px"]
    z_racket_ref = calib["z_racket_m"]
    z_wall = calib["z_wall_m"]

    analyzed_shots = []
    speeds_kmh = []

    for r in rallies:
        u_r, v_r = r["stroke_pos_px"]
        u_w, v_w = r["impact_pos_px"]
        dt_sec = r["flight_time_sec"]

        # Use per-stroke dynamic player depth z_racket_i and dynamic player-to-wall distance dz_m_i
        z_racket_i = float(r.get("z_racket_stroke_m", z_racket_ref))
        dz_m = float(r.get("player_to_wall_dist_m", wall_distance_m))

        x_r = (u_r - cx_prin) * z_racket_i / f_px
        y_r = (v_r - cy_prin) * z_racket_i / f_px
        x_w = (u_w - cx_prin) * z_wall / f_px
        y_w = (v_w - cy_prin) * z_wall / f_px

        dx_m = x_w - x_r
        dy_m = y_w - y_r

        dist_3d_m = float(np.sqrt(dx_m**2 + dy_m**2 + dz_m**2))
        speed_kmh = float(np.clip((dist_3d_m / max(0.18, dt_sec)) * 3.6, 16.0, 115.0))
        speeds_kmh.append(speed_kmh)

        pose_info = classify_stroke_and_posture(
            r["stroke_frame"],
            r["stroke_pos_px"],
            det_frames,
            fps=fps,
            handedness=handedness,
        )

        wall_uv = project_to_wall_square(r["impact_pos_px"], H_wall)
        in_target = (0.0 <= wall_uv[0] <= 1.0) and (0.0 <= wall_uv[1] <= 1.0)

        shot_entry = {
            **r,
            "speed_kmh": round(speed_kmh, 1),
            "distance_3d_m": round(dist_3d_m, 2),
            "player_to_wall_dist_m": round(dz_m, 2),
            "z_racket_stroke_m": round(z_racket_i, 2),
            "stroke_type": pose_info["stroke_type"],
            "shoulder_mid_px": pose_info["shoulder_mid_px"],
            "contact_offset_px": pose_info["contact_offset_px"],
            "wrist_offset_px": pose_info["wrist_offset_px"],
            "unit_turn_ratio": pose_info["unit_turn_ratio"],
            "rel_spacing_ratio": pose_info["rel_spacing_ratio"],
            "knee_angle_deg": pose_info["knee_angle_deg"],
            "posture_note": pose_info["posture_note"],
            "wall_target_uv": wall_uv,
            "inside_target_quad": in_target,
        }
        analyzed_shots.append(shot_entry)

    rally_period_s = track_payload["diagnostics"]["rally_period_sec"]
    # Outbound racket-to-wall flight accounts for ~33% of total wall-rally period
    expected_speed_kmh = (wall_distance_m / max(0.20, rally_period_s * 0.33)) * 3.6
    median_speed_kmh = float(np.median(speeds_kmh)) if speeds_kmh else 0.0

    fh_count = sum(1 for s in analyzed_shots if s["stroke_type"] == "Forehand")
    bh_count = sum(1 for s in analyzed_shots if s["stroke_type"] == "Backhand")

    summary = {
        "total_strokes": len(analyzed_shots),
        "forehand_count": fh_count,
        "backhand_count": bh_count,
        "median_speed_kmh": round(median_speed_kmh, 1),
        "max_speed_kmh": round(float(np.max(speeds_kmh)), 1) if speeds_kmh else 0.0,
        "sanity_check_expected_kmh": round(expected_speed_kmh, 1),
        "target_hit_rate_pct": round(
            100.0
            * sum(1 for s in analyzed_shots if s["inside_target_quad"])
            / max(1, len(analyzed_shots)),
            1,
        ),
    }

    return calib, summary, analyzed_shots


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="data/raw_videos/sample.mp4")
    parser.add_argument(
        "--wall-dist",
        type=float,
        default=7.0,
        help="Nominal baseline player-to-wall distance in meters (default: 7.0m)",
    )
    parser.add_argument(
        "--handedness", type=str, default="right", choices=["right", "left"]
    )
    args = parser.parse_args()

    clip_name = os.path.splitext(os.path.basename(args.video))[0]
    quad_file = f"cache/{clip_name}_wall_quad.json"
    det_file = f"cache/{clip_name}_detections.json"
    track_file = f"cache/{clip_name}_tracks_and_events.json"
    out_analysis_file = f"cache/{clip_name}_analysis.json"
    out_csv_file = f"outputs/{clip_name}_metrics.csv"

    with open(quad_file, "r") as f:
        quad_payload = json.load(f)
    with open(det_file, "r") as f:
        det_payload = json.load(f)
    with open(track_file, "r") as f:
        track_payload = json.load(f)

    calib, summary, shots = analyze_rallies(
        track_payload,
        det_payload,
        quad_payload,
        wall_distance_m=args.wall_dist,
        handedness=args.handedness,
    )

    full_output = {
        "clip_name": clip_name,
        "calibration": calib,
        "summary": summary,
        "shots": shots,
    }
    with open(out_analysis_file, "w") as f:
        json.dump(full_output, f, indent=2)

    os.makedirs(os.path.dirname(out_csv_file), exist_ok=True)
    if shots:
        csv_keys = [
            "shot_number",
            "stroke_time_sec",
            "impact_time_sec",
            "flight_time_sec",
            "audio_verified",
            "stroke_type",
            "speed_kmh",
            "player_to_wall_dist_m",
            "z_racket_stroke_m",
            "wall_target_uv",
            "inside_target_quad",
            "unit_turn_ratio",
            "rel_spacing_ratio",
            "knee_angle_deg",
            "posture_note",
        ]
        with open(out_csv_file, "w", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=csv_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(shots)

    print("\n" + "=" * 106)
    print(
        "PASS 2B: DRIFT-DECOUPLED CAMERA CALIBRATION, DYNAMIC PLAYER DEPTH & BIOMECHANICS"
    )
    print("=" * 106)
    print(
        f"Solved Camera Focal Length (f) : {calib['focal_length_px']:.1f} px (Filtered {calib['dropped_ground_bounces']} non-wall bounce)"
    )
    print(
        f"Median Ball Size (Racket/Wall) : {calib['d_racket_median_px']:.1f} px (Ref Z={calib['z_racket_m']:.2f}m) -> {calib['d_wall_median_px']:.1f} px (Wall Z={calib['z_wall_m']:.2f}m)"
    )
    print(
        f"Dynamic Player-to-Wall Range   : {calib['dynamic_wall_dist_min_m']:.2f}m to {calib['dynamic_wall_dist_max_m']:.2f}m (Nominal Baseline = {calib['wall_distance_m']:.2f}m)"
    )
    if calib["z_player_crouched_check_m"] is not None:
        print(
            f"Player Box Depth Sanity Check  : {calib['z_player_crouched_check_m']:.2f}m vs Racket {calib['z_racket_m']:.2f}m ({calib['player_depth_agreement_pct']:.1f}% diff)"
        )
    print(
        f"Speed Sanity Check (Step 8)    : Median = {summary['median_speed_kmh']:.1f} km/h | Theoretical = {summary['sanity_check_expected_kmh']:.1f} km/h"
    )
    print(
        f"Stroke Breakdown               : {summary['total_strokes']} Total ({summary['forehand_count']} Forehands, {summary['backhand_count']} Backhands)"
    )
    print("-" * 106)
    for s in shots:
        knee_str = (
            f"{s['knee_angle_deg']:5.1f} deg"
            if is_valid_num(s["knee_angle_deg"])
            else "    N/A  "
        )
        spc_str = (
            f"{s['rel_spacing_ratio']:4.2f}x"
            if is_valid_num(s.get("rel_spacing_ratio"))
            else " N/A "
        )
        ut_str = (
            f"{s['unit_turn_ratio']:4.2f}"
            if is_valid_num(s.get("unit_turn_ratio"))
            else " N/A"
        )
        dz_val = s.get("player_to_wall_dist_m", calib["wall_distance_m"])
        uv_x, uv_y = s["wall_target_uv"]
        print(
            f"  #{s['shot_number']:02d} | {s['stroke_type']:8s} | {s['speed_kmh']:5.1f} km/h | "
            f"Dist: {dz_val:4.2f}m | Wall: ({uv_x:+.2f},{uv_y:+.2f}) | Knee: {knee_str} | Space: {spc_str} | Turn: {ut_str} | {s['posture_note']}"
        )
    print("=" * 106)
    print(f"[Saved] Analysis JSON : {out_analysis_file}")
    print(f"[Saved] Metrics CSV   : {out_csv_file}")
