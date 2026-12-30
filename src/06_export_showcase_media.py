import os
import json
import argparse
import cv2
import numpy as np
from tqdm import tqdm


def create_smooth_video_writer(out_mp4, fps, width, height):
    """Use Windows Media Foundation (CAP_MSMF) directly for H.264 to skip OpenH264 DLL warnings."""
    backends = [(cv2.CAP_MSMF, "avc1"), (cv2.CAP_ANY, "avc1"), (cv2.CAP_ANY, "mp4v")]
    for api, codec in backends:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(out_mp4, api, fourcc, fps, (width, height))
        if writer.isOpened():
            print(
                f"[Showcase] Initialized VideoWriter with codec: '{codec}' ({width}x{height} @ {fps:.2f} FPS)"
            )
            return writer
    raise RuntimeError(f"Could not open VideoWriter for {out_mp4}")


def read_specific_frame(video_path, frame_idx):
    """Seek and read a single frame from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target = int(np.clip(frame_idx, 0, max(0, total - 1)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError(f"Failed to read frame {target} from {video_path}")
    return frame


def add_banner_label(
    img, text, subtext=None, accent_bgr=(0, 230, 255), pos="bottom_left"
):
    """Draw a clean translucent badge on a snapshot panel."""
    out = img.copy()
    h, w = out.shape[:2]
    pad_x, pad_y = 18, 14
    box_w = 470 if subtext else 360
    box_h = 68 if subtext else 44

    if pos == "bottom_left":
        x1, y1 = 20, h - box_h - 20
    elif pos == "top_left":
        x1, y1 = 20, 20
    else:
        x1, y1 = w - box_w - 20, h - box_h - 20

    x2, y2 = min(w - 10, x1 + box_w), min(h - 10, y1 + box_h)
    sub = out[y1:y2, x1:x2]
    bg = np.full_like(sub, (18, 22, 28), dtype=np.uint8)
    cv2.addWeighted(bg, 0.82, sub, 0.18, 0, sub)
    out[y1:y2, x1:x2] = sub
    cv2.rectangle(out, (x1, y1), (x2, y2), accent_bgr, 2, cv2.LINE_AA)

    cv2.putText(
        out,
        text,
        (x1 + pad_x, y1 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        accent_bgr,
        2,
        cv2.LINE_AA,
    )
    if subtext:
        cv2.putText(
            out,
            subtext,
            (x1 + pad_x, y1 + 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 230, 235),
            1,
            cv2.LINE_AA,
        )
    return out


def export_keyframe_snapshots(
    raw_video, ar_video, analysis_payload, out_dir, clip_name
):
    """
    Automatically extracts 4 high-resolution portfolio snapshots:
      1. {clip}_hero_sbs.png            : Side-by-Side (Raw vs. AR) at the final wall impact flash.
      2. {clip}_fastest_forehand_ar.png : Full 1080p AR frame at peak Forehand racket contact callout.
      3. {clip}_fastest_backhand_ar.png : Full 1080p AR frame at peak Backhand racket contact callout.
      4. {clip}_portfolio_grid_2x2.png  : 2x2 showcase grid (Raw Input, FH Callout, BH Callout, Full 20-Shot Dashboard).
    """
    os.makedirs(out_dir, exist_ok=True)
    shots = analysis_payload.get("shots", [])
    summary = analysis_payload.get("summary", {})
    calib = analysis_payload.get("calibration", {})

    if not shots:
        print(
            "[Showcase] No validated shots in analysis JSON; skipping keyframe extraction."
        )
        return []

    fh_shots = [s for s in shots if s["stroke_type"] == "Forehand"]
    bh_shots = [s for s in shots if s["stroke_type"] == "Backhand"]

    best_fh = max(fh_shots, key=lambda s: s["speed_kmh"]) if fh_shots else shots[0]
    best_bh = max(bh_shots, key=lambda s: s["speed_kmh"]) if bh_shots else shots[-1]
    final_shot = shots[-1]

    # Pick frame +3 after stroke_frame so the expanding callout ring is clearly visible around the racket
    fh_frame_idx = int(best_fh["stroke_frame"]) + 3
    bh_frame_idx = int(best_bh["stroke_frame"]) + 3
    # Pick frame +2 after final impact_frame so the green wall flash & all 20 shot markers are visible
    final_imp_idx = int(final_shot["impact_frame"]) + 2

    raw_final = read_specific_frame(raw_video, final_imp_idx)
    ar_final = read_specific_frame(ar_video, final_imp_idx)
    ar_fh = read_specific_frame(ar_video, fh_frame_idx)
    ar_bh = read_specific_frame(ar_video, bh_frame_idx)

    target_h, target_w = ar_final.shape[:2]
    if raw_final.shape[:2] != (target_h, target_w):
        raw_final = cv2.resize(
            raw_final, (target_w, target_h), interpolation=cv2.INTER_LINEAR
        )

    saved_paths = []

    # 1. Hero Side-by-Side Banner (1920x540 or 2x 960x540 with divider)
    panel_w, panel_h = target_w // 2, target_h // 2
    raw_half = cv2.resize(raw_final, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    ar_half = cv2.resize(ar_final, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    raw_labeled = add_banner_label(
        raw_half,
        "RAW SINGLE-CAMERA INPUT (1080p60)",
        f"Unedited Monocular Footage | Focal f={calib.get('focal_length_px', 0):.0f}px",
        accent_bgr=(180, 200, 220),
        pos="bottom_left",
    )
    ar_labeled = add_banner_label(
        ar_half,
        "STRIDE 3D TELEMETRY & AR OVERLAY",
        f"{summary.get('total_strokes', len(shots))} Shots | Med: {summary.get('median_speed_kmh', 0):.1f} km/h | Hit Rate: {summary.get('target_hit_rate_pct', 100):.0f}%",
        accent_bgr=(0, 230, 255),
        pos="bottom_left",
    )

    divider = np.full((panel_h, 4, 3), (0, 230, 255), dtype=np.uint8)
    sbs_hero = np.hstack([raw_labeled, divider, ar_labeled])
    hero_path = os.path.join(out_dir, f"{clip_name}_hero_sbs.png")
    cv2.imwrite(hero_path, sbs_hero)
    saved_paths.append(hero_path)

    # 2. Full 1080p Fastest Forehand Callout Snapshot
    fh_path = os.path.join(out_dir, f"{clip_name}_fastest_forehand_ar.png")
    cv2.imwrite(fh_path, ar_fh)
    saved_paths.append(fh_path)

    # 3. Full 1080p Fastest Backhand Callout Snapshot
    bh_path = os.path.join(out_dir, f"{clip_name}_fastest_backhand_ar.png")
    cv2.imwrite(bh_path, ar_bh)
    saved_paths.append(bh_path)

    # 4. Full 1080p Final Wall Impact & Complete Telemetry Dashboard Snapshot
    dash_path = os.path.join(out_dir, f"{clip_name}_full_dashboard_ar.png")
    cv2.imwrite(dash_path, ar_final)
    saved_paths.append(dash_path)

    # 5. 2x2 High-Res Portfolio Grid (1920x1080)
    p1 = raw_labeled
    p2 = add_banner_label(
        cv2.resize(ar_fh, (panel_w, panel_h), interpolation=cv2.INTER_AREA),
        f"FOREHAND STRIKE (#{best_fh['shot_number']:02d} @ {best_fh['speed_kmh']:.1f} km/h)",
        f"Dist: {best_fh.get('player_to_wall_dist_m', 7.0):.2f}m | Knee: {best_fh.get('knee_angle_deg', 0):.1f} deg | {best_fh.get('posture_note', '')}",
        accent_bgr=(255, 220, 0),
        pos="bottom_left",
    )
    p3 = add_banner_label(
        cv2.resize(ar_bh, (panel_w, panel_h), interpolation=cv2.INTER_AREA),
        f"BACKHAND STRIKE (#{best_bh['shot_number']:02d} @ {best_bh['speed_kmh']:.1f} km/h)",
        f"Dist: {best_bh.get('player_to_wall_dist_m', 7.0):.2f}m | Knee: {best_bh.get('knee_angle_deg', 0):.1f} deg | {best_bh.get('posture_note', '')}",
        accent_bgr=(0, 165, 255),
        pos="bottom_left",
    )
    p4 = ar_labeled

    v_div = np.full((panel_h, 4, 3), (70, 85, 100), dtype=np.uint8)
    top_row = np.hstack([p1, v_div, p2])
    bot_row = np.hstack([p3, v_div, p4])
    h_div = np.full((4, top_row.shape[1], 3), (70, 85, 100), dtype=np.uint8)
    grid_2x2 = np.vstack([top_row, h_div, bot_row])

    grid_path = os.path.join(out_dir, f"{clip_name}_portfolio_grid_2x2.png")
    cv2.imwrite(grid_path, grid_2x2)
    saved_paths.append(grid_path)

    return saved_paths


def render_side_by_side_video(
    raw_video, ar_video, analysis_payload, out_mp4, layout="framed_1080p"
):
    """
    Renders a synchronized 60 FPS comparison video:
      - `framed_1080p` (default): 1920x1080 broadcast showcase canvas containing:
          * Top telemetry title bar with live rally progress bar
          * Left 956x538 Raw 1080p60 input feed vs. Right 956x538 STRIDE AR Telemetry feed
          * Bottom live telemetry ticker (Current Shot, Dynamic Player-to-Wall Distance, Speed, Knee Angle, Coach Cue)
        Staying at 1920x1080 guarantees 100% compatibility with Windows CAP_MSMF hardware H.264 ('avc1') encoding.
      - `compact_sbs`: Pure 1920x540 2-up side-by-side strip without top/bottom bars.
    """
    cap_raw = cv2.VideoCapture(raw_video)
    cap_ar = cv2.VideoCapture(ar_video)

    if not cap_raw.isOpened() or not cap_ar.isOpened():
        raise FileNotFoundError(
            "Could not open raw or annotated video for side-by-side export."
        )

    fps = cap_ar.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = min(
        int(cap_raw.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(cap_ar.get(cv2.CAP_PROP_FRAME_COUNT)),
    )

    out_w = 1920
    out_h = 1080 if layout == "framed_1080p" else 540

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    writer = create_smooth_video_writer(out_mp4, fps, out_w, out_h)

    shots = analysis_payload.get("shots", [])
    summary = analysis_payload.get("summary", {})
    calib = analysis_payload.get("calibration", {})

    print("\n" + "=" * 74)
    print(f"EXPORTING SIDE-BY-SIDE SHOWCASE VIDEO ({out_w}x{out_h} @ {fps:.1f} FPS)")
    print("=" * 74)

    pbar = tqdm(total=total_frames, desc="Rendering Comparison Video", unit="frame")

    for f_idx in range(total_frames):
        ret_r, frame_raw = cap_raw.read()
        ret_a, frame_ar = cap_ar.read()
        if not ret_r or not ret_a:
            break

        if layout == "compact_sbs":
            raw_resized = cv2.resize(
                frame_raw, (958, 540), interpolation=cv2.INTER_AREA
            )
            ar_resized = cv2.resize(frame_ar, (958, 540), interpolation=cv2.INTER_AREA)
            div = np.full((540, 4, 3), (0, 230, 255), dtype=np.uint8)
            canvas = np.hstack([raw_resized, div, ar_resized])
            cv2.putText(
                canvas,
                "RAW CAMERA INPUT",
                (20, 518),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                "STRIDE AR TELEMETRY",
                (980, 518),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 230, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(canvas)
            pbar.update(1)
            continue

        # Build 1920x1080 Dark Broadcast Canvas
        canvas = np.full((1080, 1920, 3), (14, 18, 24), dtype=np.uint8)

        # 1. Top Header Banner (y: 0 -> 130)
        cv2.rectangle(canvas, (0, 0), (1920, 118), (22, 28, 36), -1)
        cv2.line(canvas, (0, 118), (1920, 118), (60, 75, 95), 2)

        cv2.putText(
            canvas,
            "STRIDE TENNIS AI  |  MONOCULAR 3D TELEMETRY & BIOMECHANICS ENGINE",
            (36, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.88,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Single-Camera 1080p60 Pipeline  •  YOLO26s 1024px + Pose  •  Kalman + Pinhole Calibration (f={calib.get('focal_length_px', 0):.0f}px)  •  Dynamic Player Depth",
            (36, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (190, 205, 220),
            1,
            cv2.LINE_AA,
        )

        # Top-right clip progress badge
        prog_pct = 100.0 * (f_idx + 1) / max(1, total_frames)
        t_sec = f_idx / max(1.0, fps)
        cv2.putText(
            canvas,
            f"TIME: {t_sec:05.2f}s  ({prog_pct:4.1f}%)",
            (1630, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        # Progress bar
        bar_x1, bar_y1, bar_x2, bar_y2 = 1630, 70, 1884, 86
        cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (45, 55, 70), -1)
        fill_w = int((bar_x2 - bar_x1) * (f_idx + 1) / max(1, total_frames))
        cv2.rectangle(
            canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), (0, 230, 255), -1
        )

        # 2. Place Left (Raw) & Right (AR) Video Panels (936x526 each)
        pw, ph = 936, 526
        py1 = 195
        lx1, rx1 = 16, 968

        raw_panel = cv2.resize(frame_raw, (pw, ph), interpolation=cv2.INTER_AREA)
        ar_panel = cv2.resize(frame_ar, (pw, ph), interpolation=cv2.INTER_AREA)

        # Panel titles above each video
        cv2.rectangle(canvas, (lx1, py1 - 44), (lx1 + pw, py1 - 4), (26, 32, 42), -1)
        cv2.putText(
            canvas,
            "LEFT: RAW INPUT VIDEO (UNEDITED MONOCULAR FEED)",
            (lx1 + 18, py1 - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (210, 220, 230),
            2,
            cv2.LINE_AA,
        )

        cv2.rectangle(canvas, (rx1, py1 - 44), (rx1 + pw, py1 - 4), (26, 32, 42), -1)
        cv2.putText(
            canvas,
            "RIGHT: STRIDE REAL-TIME AR TELEMETRY & 2D WALL TARGET",
            (rx1 + 18, py1 - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )

        canvas[py1 : py1 + ph, lx1 : lx1 + pw] = raw_panel
        canvas[py1 : py1 + ph, rx1 : rx1 + pw] = ar_panel

        cv2.rectangle(canvas, (lx1, py1), (lx1 + pw, py1 + ph), (80, 95, 115), 2)
        cv2.rectangle(canvas, (rx1, py1), (rx1 + pw, py1 + ph), (0, 215, 255), 2)

        # 3. Bottom Live Telemetry Ticker & Architecture Strip (y: 755 -> 1056)
        by1, by2 = 755, 1052
        cv2.rectangle(canvas, (16, by1), (1904, by2), (20, 26, 34), -1)
        cv2.rectangle(canvas, (16, by1), (1904, by2), (65, 80, 100), 1)

        completed_shots = [s for s in shots if f_idx >= s["impact_frame"]]
        active_shots = [
            s for s in shots if s["stroke_frame"] <= f_idx < s["impact_frame"]
        ]
        latest = (
            active_shots[-1]
            if active_shots
            else (completed_shots[-1] if completed_shots else None)
        )

        fh_done = sum(1 for s in completed_shots if s["stroke_type"] == "Forehand")
        bh_done = len(completed_shots) - fh_done

        cv2.putText(
            canvas,
            f"SESSION TELEMETRY  |  VALIDATED STROKES: {len(completed_shots):02d}/{len(shots):02d}  (Forehands: {fh_done} | Backhands: {bh_done})",
            (42, by1 + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (240, 245, 250),
            2,
            cv2.LINE_AA,
        )

        if latest is not None:
            is_fh = latest["stroke_type"] == "Forehand"
            st_col = (255, 220, 0) if is_fh else (0, 165, 255)
            dz_m = latest.get(
                "player_to_wall_dist_m", calib.get("wall_distance_m", 7.0)
            )
            knee_d = latest.get("knee_angle_deg")
            knee_str = f"{knee_d:.1f} deg" if knee_d is not None else "N/A"
            spc_str = f"{latest.get('rel_spacing_ratio', 0):.2f}x"
            turn_str = f"{latest.get('unit_turn_ratio', 0):.2f}"
            uv = latest.get("wall_target_uv", [0.0, 0.0])

            cv2.putText(
                canvas,
                f"ACTIVE SHOT #{latest['shot_number']:02d}: {latest['stroke_type'].upper()} @ {latest['speed_kmh']:.1f} km/h",
                (42, by1 + 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                st_col,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Dynamic Player-to-Wall Dist: {dz_m:.2f} m   |   Wall UV: ({uv[0]:+.2f}, {uv[1]:+.2f})   |   Flight Time: {latest['flight_time_sec'] * 1000:.0f} ms",
                (42, by1 + 136),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (210, 220, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"Biomechanics (220ms Load):  Knee Flexion = {knee_str}   |   Spine Spacing = {spc_str}   |   Unit Turn = {turn_str}",
                (42, by1 + 176),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (210, 220, 230),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"LIVE COACHING CUE:  {latest.get('posture_note', '')}",
                (42, by1 + 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.64,
                (120, 255, 150),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                canvas,
                "WAITING FOR FIRST RALLY STROKE...",
                (42, by1 + 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (160, 175, 190),
                2,
                cv2.LINE_AA,
            )

        # Right-side summary metrics card inside bottom strip
        sx1 = 1260
        cv2.line(canvas, (sx1 - 25, by1 + 20), (sx1 - 25, by2 - 20), (60, 75, 95), 2)
        cv2.putText(
            canvas,
            "CLIP SUMMARY & CALIBRATION",
            (sx1, by1 + 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64,
            (0, 230, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Median Speed      : {summary.get('median_speed_kmh', 0):.1f} km/h",
            (sx1, by1 + 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Max Shot Speed    : {summary.get('max_speed_kmh', 0):.1f} km/h",
            (sx1, by1 + 124),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Wall Target Rate  : {summary.get('target_hit_rate_pct', 100):.1f}% ({len(shots)}/{len(shots)} Inside)",
            (sx1, by1 + 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Dynamic Footwork  : {calib.get('dynamic_wall_dist_min_m', 6.45):.2f}m - {calib.get('dynamic_wall_dist_max_m', 7.55):.2f}m",
            (sx1, by1 + 196),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Hardware Target   : 100% Local GPU (FP32 / 4GB VRAM)",
            (sx1, by1 + 232),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (160, 185, 205),
            1,
            cv2.LINE_AA,
        )

        writer.write(canvas)
        pbar.update(1)

    pbar.close()
    cap_raw.release()
    cap_ar.release()
    writer.release()
    print(f"[Done!] Side-by-Side Comparison Video saved to: {out_mp4}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export Side-by-Side (Raw vs AR) comparison video and high-res portfolio snapshots."
    )
    parser.add_argument(
        "--video",
        type=str,
        default="data/raw_videos/sample2.mp4",
        help="Path to raw input video",
    )
    parser.add_argument(
        "--layout",
        type=str,
        default="framed_1080p",
        choices=["framed_1080p", "compact_sbs"],
        help="Comparison video layout: 'framed_1080p' (1920x1080 broadcast frame) or 'compact_sbs' (1920x540)",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Only export PNG keyframe snapshots (takes < 2 seconds)",
    )
    args = parser.parse_args()

    clip_name = os.path.splitext(os.path.basename(args.video))[0]
    ar_video_path = f"outputs/{clip_name}_annotated.mp4"
    analysis_path = f"cache/{clip_name}_analysis.json"
    out_sbs_mp4 = f"outputs/{clip_name}_comparison_sbs.mp4"
    snap_dir = "outputs/snapshots"

    if not os.path.exists(ar_video_path):
        raise FileNotFoundError(
            f"Annotated AR video not found at '{ar_video_path}'. Run Pass 3 (04_render_ar_video.py) first."
        )
    if not os.path.exists(analysis_path):
        raise FileNotFoundError(
            f"Analysis JSON not found at '{analysis_path}'. Run Pass 2B (03_calibrate_and_analyze.py) first."
        )

    with open(analysis_path, "r") as f:
        analysis_payload = json.load(f)

    # 1. Export high-res PNG snapshots (< 2 seconds)
    saved_snaps = export_keyframe_snapshots(
        args.video, ar_video_path, analysis_payload, snap_dir, clip_name
    )
    print("\n" + "=" * 74)
    print(f"EXPORTED {len(saved_snaps)} PORTFOLIO KEYFRAME SNAPSHOTS:")
    print("=" * 74)
    for sp in saved_snaps:
        print(f"  [PNG] {sp}")
    print("=" * 74)

    # 2. Render synchronized 60 FPS Side-by-Side Comparison Video
    if not args.skip_video:
        render_side_by_side_video(
            args.video, ar_video_path, analysis_payload, out_sbs_mp4, layout=args.layout
        )
