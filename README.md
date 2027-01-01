# STRIDE Tennis AI: Monocular Wall-Practice Telemetry & Biomechanics Engine

**STRIDE** (*Stroke Tracking, Rally Intelligence & Dynamic Evaluation*) is an offline, single-camera computer vision (**Monocular CV** *[single-camera 3D vision]*) pipeline that transforms standard smartphone video of tennis wall practice into estimated 3D ball speed telemetry (clipped to $16\text{--}115\text{ km/h}$), 2D wall shot-placement maps, and biomechanical posture coaching—running $100\%$ locally on consumer GPUs (tested on an NVIDIA GTX 1650 with $4\text{ GB}$ VRAM).

---

## 1. Quick Overview (How This Works)

* **Input:** Video recorded from a single stationary camera ($1080\text{p}$ at $60\text{ FPS}$).
* **Local GPU Perception:** High-resolution $1024 \times 1024$ stretched **YOLO26s** *[real-time object detector]* fine-tuned for tiny, fast-moving tennis ball ($0.945\text{ mAP50}$, $0.762\text{ mAP50-95}$, $97.5\%$ precision, $94.7\%$ recall) and racket ($0.832\text{ mAP50}$, $93.6\%$ precision, $78.9\%$ recall) detection + **YOLO26s-pose** *[human skeletal joint tracker]* for 17-keypoint body tracking.
* **Physics & Signal Processing:** A gravity-biased **Kalman Filter** *[predictive motion tracker]* with **Rebound Re-Acquisition** *[post-impact velocity snap]*, **Dead-End Coast Pruning** *[false floor-spike removal]*, a 1D **Z-Score** *[standardized statistical deviation]* depth-proximity wave, **Wall-First Backward Ballistic Tracing** *[apex-to-racket launch solver]*, **Gap-Aware Occlusion Recovery** *[missed rally detector]*, **Autocorrelation** *[repeating wave pattern math]* for rally timing, **Parabolic Interpolation** *[3-point sub-frame curve fitting]*, and **Drift-Decoupled Pinhole Calibration** with **Dynamic Player Depth** *[tilt-compensated ankle raycasting + torso-spine scaling]* to produce estimated 3D ball speeds (limited to $16\text{--}115\text{ km/h}$).
* **Biomechanics Engine:** Combines a **4-Signature Stroke Classifier** *[prep, swing vector, wrist coupling & contact anchor]* with a $220\text{ ms}$ window up to and just after contact to measure knee angles ($^\circ$) and **Spine-Normalized Spacing** *[ball-to-body distance less affected by sideways turns]* to generate live coaching cues.
* **AR Video & Dashboard:** Rendered via Python, OpenCV, and SciPy using **Planar Homography** *[2D perspective warp matrix]*, **EMA Smoothing** *[jitter-free moving average]*, and hardware-accelerated H.264 (`avc1`) encoding.

---

## 2. Tech Stack, Models & Core Libraries

| Category | Technology / Model | Role in Pipeline & Plain-English Note |
| :--- | :--- | :--- |
| **Language** | **Python 3.11** | Core programming language running all vision, physics, and rendering scripts. |
| **Environment** | **Miniconda** | Lightweight package & virtual environment manager *[isolated Python sandbox]*. |
| **Deep Learning** | **PyTorch (CUDA 12.4)** | GPU tensor library executing neural networks on NVIDIA hardware. |
| **Ball/Racket Model** | **YOLO26s** (`yolo26s.pt`) | Pretrained & custom fine-tuned object detector run at $1024 \times 1024$ stretched resolution. |
| **Skeleton Model** | **YOLO26s-pose** (`yolo26s-pose.pt`) | Extracts 17 **COCO Keypoints** *[standard human joint coordinates]* per frame. |
| **Computer Vision** | **OpenCV (`cv2`)** | Frame reading, homography warping, interactive GUI tools, and H.264 video encoding. |
| **Signal Processing** | **SciPy (`scipy.signal`)** | Runs **Savitzky-Golay Filtering** *[polynomial curve smoothing]*, peak finding, and autocorrelation. |
| **Numerical Math** | **NumPy** | Fast matrix algebra for Kalman state vectors and 3D pinhole projection. |
| **Audio Analysis** | **Librosa** | **Acoustic Onset Detection** *[sound spike timestamp finder]* for audio-visual impact fusion. |
| **Diagnostics** | **Matplotlib & tqdm** | Generates 3-panel waveform diagnostic charts and live terminal progress bars. |

---

## 3. Project Folder Structure

```text
stride-tennis/
│
├── run_pipeline.py                  # Master 1-command runner executing Pass 0 through Pass 3
├── requirements.txt                 # Reproducible Python package dependencies
├── .gitignore                       # Excludes raw videos, .pt weights, runs/, and cache/*.json
├── README.md                        # Project documentation
│
├── assets/                          # Curated lightweight outputs tracked in Git for showcase
│   ├── sample_diagnostics.png       # 3-panel trajectory, proximity wave & autocorrelation plot
│   └── sample_metrics.csv           # Estimated shot speeds, wall UV coords & posture cues
│
├── data/
│   ├── raw_videos/
│   │   ├── sample.mp4               # Input raw tennis wall-practice video 1
│   │   └── sample2.mp4              # Input raw tennis wall-practice video 2
│   ├── frames_2fps/                 # Sampled 2 FPS images & YOLO .txt labels (for fine-tuning)
│   │   ├── images/
│   │   └── labels/
│   └── dataset/                     # 80/20 Train/Val split + tennis_wall.yaml config
│
├── models/
│   ├── yolo26s.pt                   # Base pretrained COCO object detector weights
│   ├── yolo26s-pose.pt              # Pretrained 17-keypoint human pose estimation weights
│   └── stride_ball_racket_best.pt   # Custom fine-tuned 1024x1024 2-class detector weights
│
├── cache/
│   ├── sample_wall_quad.json        # Saved 4 wall corners & 3x3 homography matrices
│   ├── sample_detections.json       # Frame-indexed raw ball, racket, and pose detections
│   ├── sample_tracks_and_events.json# Kalman-smoothed trajectory & sub-frame stroke/wall events
│   └── sample_analysis.json         # Calibrated focal length, estimated 3D speeds & biomechanics
│
├── outputs/
│   ├── sample_diagnostics.png       # 3-panel trajectory, proximity wave & autocorrelation plot
│   ├── sample_metrics.csv           # Spreadsheet of estimated shot speeds, wall UV & posture cues
│   └── sample_annotated.mp4         # Final 1080p AR video (same FPS as input) with telemetry HUD
│
└── src/
    ├── 01_setup_and_cache.py        # Pass 0 (Wall Quad GUI) & Pass 1 (Batched GPU Inference)
    ├── 02_track_and_detect_events.py# Pass 2A (Static Filter, Kalman Tracker, Ballistic Tracer)
    ├── 03_calibrate_and_analyze.py  # Pass 2B (Focal Length Solver, Dynamic Depth & Biomechanics)
    ├── 04_render_ar_video.py        # Pass 3 (1080p AR Overlays, Mini-Map & Speed Bar Chart)
    └── 05_sample_and_finetune.py    # 2 FPS Sampler, OpenCV Label Reviewer & 1024x1024 Trainer
```

---

## 4. Environment Setup & Hardware Verification

Follow these exact steps on Windows using **Anaconda PowerShell Prompt** to build a reproducible GPU environment.

### Step 4.1: Create & Activate the Conda Environment
```powershell
# Navigate to your project folder and create required subdirectories
cd D:\Pro\stride-tennis
mkdir data\raw_videos, models, cache, outputs, assets, src

# Create an isolated Python 3.11 environment named 'stride'
conda create -n stride python=3.11 -y
conda activate stride
```

### Step 4.2: Install PyTorch with CUDA 12.4 Support
Installing PyTorch with the explicit `--index-url` ensures you get GPU acceleration instead of the slow CPU-only version:
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Step 4.3: Install Computer Vision, Signal & Audio Packages
```powershell
pip install -r requirements.txt
# Or install directly:
pip install ultralytics opencv-python scipy numpy matplotlib librosa tqdm soundfile
```

### Step 4.4: Verify GPU & CUDA Detection
Run this one-liner in your terminal to confirm PyTorch sees your NVIDIA GPU:
```powershell
python -c "import torch, cv2, scipy, librosa, ultralytics; print('CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```
* **Expected Output:** `CUDA Available: True | GPU: NVIDIA GeForce GTX 1650`

> **(?) Hardware Note — Adapting to Your GPU Specs (Tested on GTX 1650 4GB):**
> * **Why FP32 is Default (`half=False`, `amp=False`):** Mixed precision (`FP16`) is disabled to avoid known `NaN` *[Not-a-Number math overflow]* issues on GTX 16-series GPUs. All inference and training scripts (`01` and `05`) default to native 32-bit floating-point math (`batch=8` for inference, `batch=2` for training) so the pipeline runs reliably within a $4\text{ GB}$ VRAM ceiling (tested on a GTX 1650).
> * **Have an RTX 20/30/40-Series GPU or $\ge 8\text{ GB}$ VRAM?** You can safely increase `--batch 16` (or `32`) in `run_pipeline.py` and set `half=True` / `amp=True` inside `src/01_setup_and_cache.py` and `src/05_sample_and_finetune.py` for $\approx 2\times$ faster Tensor Core execution.

---

## 5. Core Architecture & Scientific Principles (Step-by-Step)

Why does this pipeline work from a single camera when 3D depth ($Z$) is normally invisible in 2D video? Below is every mathematical principle and engineering fix used across the 4 passes.

### Pass 0: 4-Corner Wall Target & Planar Homography (`01_setup_and_cache.py`)
* **The Problem:** The camera views the practice wall at an angle, making a rectangular target zone look like a skewed trapezoid in pixel space.
* **The Principle — Planar Homography** *[projective transformation matrix]*:
  When you click 4 corners on the wall in Frame 0 (Top-Left, Top-Right, Bottom-Right, Bottom-Left), `cv2.getPerspectiveTransform` solves a $3 \times 3$ transformation matrix $H_{\text{wall}}$ that maps any skewed pixel coordinate $(u, v)$ on the wall directly onto a flat $[0, 1] \times [0, 1]$ unit square:

$$
\begin{bmatrix} x' \\ y' \\ w' \end{bmatrix} = H_{\text{wall}} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}, \quad u_{\text{norm}} = \frac{x'}{w'}, \quad v_{\text{norm}} = \frac{y'}{w'}
$$

* **Why We Don't Train a Neural Network to Detect the Wall:** In a static-camera clip, clicking 4 corners once takes $3\text{ seconds}$ and gives stable geometry from four manual clicks, whereas a bounding-box detector cannot capture 3D perspective tilt.

---

### Pass 1: Stretched $1024 \times 1024$ Inference & JSON Caching (`01_setup_and_cache.py`)
* **The Problem:** In a $1920 \times 1080$ video frame, a tennis ball near the player is $\approx 24\text{ px}$ wide and shrinks to $\approx 10\text{ px}$ at the wall. Standard YOLO models resize images to $640 \times 640$ with **Letterboxing** *[black padding bars]*, shrinking a $10\text{ px}$ wall ball to $\approx 3.3\text{ px}$ while wasting $\approx 44\%$ of the tensor on padding bars.
* **The Principle — Explicit `cv2.resize` High-Res Inference:**
  Pass 1 explicitly stretches each $1920 \times 1080$ frame via `cv2.resize` to $1024 \times 1024$ for ball/racket detection (preserving $\approx 95\%$ of vertical $1080\text{p}$ resolution with zero padding bars), while pose runs at `imgsz=640` on the original unstretched frame.
* **Cache-First Design:** GPU inference takes $\approx 90\text{--}150\text{ seconds}$ per clip depending on length, while tracking and math take $< 15\text{ seconds}$. Saving all raw bounding boxes and 17 pose keypoints to `cache/{clip}_detections.json` means you never have to wait for the GPU again while tuning downstream physics or overlays.

---

### Pass 2A: Static Suppression, Kalman Tracking & Ballistic Event Detection (`02_track_and_detect_events.py`)

#### 1. Pre-Tracking Static Scenery Filter, Physical Size Gate & Body/Skirt Masking
* **Static Bucket Suppression:** Pale marks on the wall or court background often look like tennis balls to a neural network. Before tracking starts, the script divides the frame into $8 \times 8\text{ px}$ spatial buckets. Any bucket holding detections for $\ge 0.8\text{ seconds}$ is flagged as static scenery and deleted.
* **Physical Size Gate & Lower-Body/Skirt Masking:** In $1080\text{p}$ footage, a tennis ball cannot exceed $45\text{ px}$ in minor-axis diameter. Dropping oversize boxes ($\min(w, h) > 45\text{ px}$) and masking out low-confidence detections within $40\text{ px}$ of the player's ankles/shoes (`kp 15, 16`), knees (`kp 13, 14`), and white skirt/hips (`kp 11, 12`) reduces false positives on clothing and shoes.

#### 2. Asymmetric Kalman Filter with Gravity Bias & Rebound Re-Acquisition
A **Kalman Filter** *[linear quadratic state estimation]* maintains a 4D state vector $\mathbf{x}_k = [c_x, c_y, v_x, v_y]^T$ (position and velocity) and predicts where the ball should appear in the next frame, governed by five domain rules:
1. **Nearest-to-Prediction Association:** Associates candidate detections by shortest Euclidean distance to the predicted position within a tight spatial gate ($82 + 18 \times \text{coasted frames}\text{ px}$) rather than highest detector confidence.
2. **Asymmetric Confidence Hysteresis** *[dual-threshold state locking]*: Starting a new track requires a confident detection ($\text{conf} \ge 0.34$) inside the active rally corridor ($[0.12W, 0.86W]$). Continuing an already-locked track accepts faint, motion-blurred detections down to $\text{conf} \ge 0.12$.
3. **Gravity-Biased Coasting:** If the ball disappears in motion blur, the filter coasts on its prediction for up to $0.18\text{ s}$ while applying a downward gravitational acceleration prior ($+g_y$).
4. **Rebound Recovery Gate:** When the racket strikes a dropping ball upward, instantaneous velocity reversal causes a linear downward prediction to overshoot toward the floor. Whenever the tracker coasts for $\ge 1\text{ frame}$ and misses the primary gate, a $240\text{ px}$ **Rebound Recovery Gate** immediately re-acquires the upward-launching ball and resets the state velocity vector $(\hat{v}_x, \hat{v}_y)$ along the post-impact trajectory.
5. **Frame-Bounds Termination:** If a coasting prediction exits the $1920 \times 1080$ frame boundaries, the track resets immediately.

#### 3. Blur-Compensated Minor-Axis Ball Sizing
* **The Problem:** During fast flight, shutter **Motion Blur** *[exposure streak along motion]* stretches the ball into an elongated pill shape along its velocity vector, artificially inflating its bounding-box width or height.
* **The Principle:** Whenever ball speed exceeds $8\text{ px/frame}$, the script uses $\min(w, h)$ (the minor axis perpendicular to motion, which is unaffected by directional blur) as the true apparent pixel diameter $d$.

#### 4. Dead-End Coast Pruning, Outlier Despiking & Savitzky-Golay Smoothing
* **Dead-End Coast Pruner:** If a coasting run terminates in an untracked gap, a $> 75\text{ px}$ rebound jump, or coasts downward while the next real detection is upward, those blind extrapolation frames are pruned. This eliminates artificial downward yellow spikes into the court floor right after racket impact.
* **Multi-Frame Outlier Despiker:** Scans $1\text{--}4\text{ frame}$ windows and removes isolated spatial excursions ($> 85\text{ px}$ and $> 1.45\times$ neighbor span away from the surrounding trajectory chord).
* **Zero-Phase Savitzky-Golay Smoothing:** Bridges tiny $1\text{--}4\text{ frame}$ dropouts via linear interpolation and runs a bidirectional **Savitzky-Golay Filter** *[local polynomial least-squares smoothing]* (`window_length=7, polyorder=2`) over contiguous jump-free segments ($\le 95\text{ px}$ step) without erasing short wall-apex turnarounds.

#### 5. 1D Depth-Proximity Wave, Wall-First Backward Ballistic Tracer & Gap Recovery
* **Combining Two Monocular Depth Cues:** Because the camera sits behind and slightly beside the player:
  * **Near the Player:** The ball is **low in the image** (large vertical pixel coordinate $c_y$) and **physically close to the lens** (large pixel diameter $d$).
  * **At the Wall:** The ball is **high in the image** (small $c_y$) and **far from the lens** (small $d$).
* **Z-Score Fusion & Autocorrelation Rally Period:** Standardizing both signals into dimensionless **Z-Scores** *[zero-mean unit-variance normalization]* yields the 1D Depth-Proximity wave $P(t)$:

$$
z_y(t) = \frac{c_y(t) - \mu_y}{\sigma_y}, \quad z_d(t) = \frac{d(t) - \mu_d}{\sigma_d}, \quad P(t) = z_y(t) + z_d(t)
$$

  Computing the normalized **Autocorrelation** *[signal cross-correlated with itself]* of $P(t)$ between $0.65\text{ s}$ and $3.0\text{ s}$ extracts the clip's natural rally period $T_{\text{rally}}$ (e.g., $1.57\text{ s}$).
* **Physics-Verified Wall Impact Troughs (`validated_wall_impacts`):**
  * Why not search forward from the court-floor bounce? In wall practice, the ball hits the court floor ($\approx 0.5\text{ s}$ before the swing), rises to chest height in front of the player, and drops slightly onto the strings. Searching forward from the floor bounce can get trapped at the floor bounce or mistake the top of the bounce arc in front of the player for a wall impact.
  * Instead, Pass 2A first validates **True Wall Impacts (`w_idx`)** by snapping each trough to its exact unsmoothed geometric apex (`argmin(raw_cy)` in $[-6, +6]$ frames), verifying it lies inside the wall target zone, and requiring the ball to subsequently fall back down toward the court by $\ge 65\text{ px}$ within the next $0.75\text{ s}$.
* **Backward Ballistic Launch Tracer (`trace_wall_impact_back_to_racket_stroke`):**
  * From each validated wall impact `w_idx`, the script traces **backward** over $[-0.76\text{ s}, -0.24\text{ s}]$ (wide enough to capture high lobs while skipping post-impact follow-through frames near the head).
  * It locks `stroke_frame` (`s_idx`) onto the exact frame in the player's waist/chest strike zone (`by >= top_sh_y + 0.05 * spine_len`) where the ball is closest to the hitting wrists (`kp 9, 10`) or `tennis-racket` box and launches upward toward the wall.
* **Gap-Aware Occlusion Recovery (`recover_missed_rallies_in_gaps`):**
  * If consecutive validated rallies are separated by $> 1.52 \times T_{\text{rally}}$, an intermediate stroke occurred whose wall bounce was partially occluded behind the player's head or raised waiting racket. The recovery pass scans inside that gap for a waist/chest wrist-racket contact followed by an upper-wall trajectory apex ($\ge 50\text{ px}$ rise) to recover missed strokes.

#### 6. 3-Point Parabolic Sub-Frame Timing & Active Audio-Visual Fusion
* **Sub-Frame Parabolic Fit:** Even at $60\text{ FPS}$, the ball travels $\approx 25\text{ cm}$ between frames. Fitting a parabola through the 3 samples $(s_{-1}, s_0, s_{+1})$ around each peak/trough locates the exact sub-frame turnaround timestamp $t^*$:

$$
t^* = k + \frac{s_{k-1} - s_{k+1}}{2(s_{k-1} - 2s_k + s_{k+1})}
$$

* **Active Audio-Visual Fusion:** `librosa` scans the audio stream (`hop_length=256`, $\approx 11.6\text{ ms}$ resolution) for acoustic onset spikes (racket string hits and wall thuds). If an acoustic transient occurs within $\pm 2.5\text{ frames}$ of $t^*$, the timestamp snaps toward the audio spike ($55\%$ audio + $45\%$ visual); if the video has no audio, it falls back seamlessly to `[VIS-ONLY]`.

---

### Pass 2B: Drift-Decoupled Calibration, Dynamic Player Depth & Biomechanics (`03_calibrate_and_analyze.py`)

#### 1. Zero-New-Model Dynamic Player Depth ($\alpha_i$) & Drift-Decoupled Focal Length ($f$)
* **The Moving-Player Problem ($\Delta D / D$ Error):** While the camera and practice wall are stationary ($Z_{\text{wall}} = \text{const}$), a tennis player constantly steps inside or behind the baseline across a rally. Assuming a fixed player-to-wall distance $\Delta Z_{\text{wall}}$ introduces up to $\pm 20\%$ speed error on individual strokes and biases the median ball size if the player systematically drifts back.
* **3-Cue Geometric Depth Fusion (Zero Extra GPU Memory):** For each stroke $i$, the script scans a $[-6, +2]$ frame window around `stroke_frame` and fuses three monocular depth proxies from the cached detections to compute the player's relative depth scale $\alpha_i = Z_{\text{racket}, i} / Z_{\text{racket, ref}}$:
  1. **Tilt-Compensated Ground-Plane Ankle Raycasting ($55\%$ weight):** Projects the player's planted ankle (`kp 15, 16`) perpendicular to the bottom edge of the 4-corner wall quad ($\text{BL} \rightarrow \text{BR}$), canceling diagonal camera tilt as the player runs laterally between corners.
  2. **Torso Spine Scaling ($30\%$ weight):** Measures the 70th-percentile 2D vertical spine length ($\lVert M_{\text{shoulder}} - M_{\text{hip}} \rVert$), which is less affected by sideways turns and scales roughly as $1 / Z_{\text{player}, i}$.
  3. **Contact Ball Diameter Ratio ($15\%$ weight):** Incorporates the local ball pixel diameter ratio $d_{\text{ref}} / d_{\text{stroke}, i}$.
* **Drift-Decoupled Pinhole Calibration:** Before solving for camera focal length $f$, each stroke's ball diameter is co-normalized to the reference baseline stance ($d_{\text{norm}, i} = d_{\text{stroke}, i} \cdot \alpha_i$, since $d_i \cdot Z_i = D_{\text{ball}} \cdot f = \text{const}$):

$$
f = \frac{\Delta Z_{\text{baseline}}}{D_{\text{ball}} \left(\frac{1}{d_{\text{wall, med}}} - \frac{1}{d_{\text{norm, med}}}\right)}, \quad Z_{\text{racket, ref}} = \frac{D_{\text{ball}} \cdot f}{d_{\text{norm, med}}}, \quad Z_{\text{wall}} = \frac{D_{\text{ball}} \cdot f}{d_{\text{wall, med}}}
$$

#### 2. Per-Stroke Dynamic Estimated 3D Outbound Speed
* Using the stationary wall depth $Z_{\text{wall}}$ and the player's per-stroke depth $Z_{\text{racket}, i} = \alpha_i \cdot Z_{\text{racket, ref}}$, the per-shot depth travel distance $\Delta Z_i = Z_{\text{wall}} - Z_{\text{racket}, i}$ and estimated 3D velocity vector are solved dynamically for every stroke (clipped to $16\text{--}115\text{ km/h}$):

$$
\Delta X_i = \frac{(u_{\text{wall}} - c_x) Z_{\text{wall}} - (u_{\text{racket}} - c_x) Z_{\text{racket}, i}}{f}, \quad \Delta Y_i = \frac{(v_{\text{wall}} - c_y) Z_{\text{wall}} - (v_{\text{racket}} - c_y) Z_{\text{racket}, i}}{f}
$$

$$
v_{\text{outbound}, i} = \text{clip}\left(\frac{\sqrt{(\Delta X_i)^2 + (\Delta Y_i)^2 + (\Delta Z_i)^2}}{t_{\text{impact}}^* - t_{\text{stroke}}^*} \times 3.6,\; 16.0,\; 115.0\right)\text{ (km/h)}
$$

#### 3. 4-Signature Biomechanical Stroke Classifier with Contact-Side Anchor (`classify_stroke_and_posture`)
* **Why Simple Midlines Fail on Inside-Out Shots & Diagonal Cameras:** When a player steps around the ball to hit an inside-out Forehand near the body midline—or whips their follow-through across the chest—single-frame 2D hip/shoulder midlines can misclassify Forehands and Backhands.
* **4 Physical Invariants Fused Across $[-12, +7]$ Frames:**
  1. **Preparation & Contact Wrist/Elbow Side (`[-10, 0]` frames):** Tracks the dominant wrist (`kp 10`) and elbow (`kp 8`) relative to the torso spine centerline during takeback and contact (`prep_side_score`, blending the median with the 80th-percentile forehand extension and 20th-percentile backhand coil).
  2. **Swing Follow-Through Velocity Vector (`[-10, 0]` $\rightarrow$ `[+2, +7]` frames):** A right-handed Forehand swings from **Right $\rightarrow$ Left** across the chest ($x_{\text{prep}} > x_{\text{follow}}$), whereas a Backhand uncoils from **Left $\rightarrow$ Right** ($x_{\text{prep}} < x_{\text{follow}}$).
  3. **Hand Dominance & Two-Handed Backhand Coupling (`[-8, 0]` frames):** Compares dominant wrist (`kp 10`) vs. non-dominant wrist (`kp 9`) horizontal ordering and detects two-handed backhand wrist clamping (`wrist_gap < 0.36x` spine length on the non-dominant side).
  4. **Contact-Side Anchor for Wide Groundstrokes:** Computes `contact_side_anchor = 0.55 * ball_rel + 0.45 * racket_score`. Whenever the ball and `tennis-racket` box at contact sit clearly outside the torso (|`contact_side_anchor`| $\ge 0.35\times$ spine length), the classifier anchors heavily on the contact ball ($40\%$), racket ($25\%$), preparation wrist ($20\%$), and hand ordering ($15\%$) so cross-body follow-throughs never flip wide Forehands into Backhands.

#### 4. Knee Angle & Spine-Normalized Spacing (Coach Cues)
* **Knee Angle up to and Just After Contact ($220\text{ ms}$ Window):** Players bend their knees deepest *before* racket contact and push upward as they hit. The script scans the $220\text{ ms}$ window up to and just after contact (`f_idx <= stroke_frame + 1`), computes the interior 2D vector angle across the **Hip–Knee–Ankle** joints using the dot-product law $\theta = \arccos\left(\frac{\vec{u} \cdot \vec{v}}{\lVert \vec{u} \rVert \lVert \vec{v} \rVert}\right)$, and records the 15th-percentile minimum angle (`knee_angle_deg`).
* **Spine-Normalized Spacing:** When a player rotates sideways into a **Unit Turn** *[coiling shoulders perpendicular to net]*, their 2D horizontal shoulder width shrinks toward zero. Normalizing horizontal ball spacing (`|ball_x - torso_center_x|`) by the **Vertical Torso Spine Length** ($\lVert M_{\text{shoulder}} - M_{\text{hip}} \rVert$) provides a spacing ratio (`rel_spacing_ratio`) less affected by sideways turns:
  * `Knee > 158 deg` $\rightarrow$ *"Bend knees more in prep (stiff legs)"*
  * `Spacing < 0.55x` $\rightarrow$ *"Jammed close to body (create spacing)"*
  * `Spacing > 1.55x` $\rightarrow$ *"Reaching outside base (move feet)"*
  * `Knee <= 138 deg` $\rightarrow$ *"Strong knee load & unit turn"*

---

### Pass 3: Smooth $1080\text{p}$ AR Rendering (`04_render_ar_video.py`)
* **EMA Skeleton Filter:** Applies an **Exponential Moving Average** *[weighted blend with previous frame]* ($\alpha = 0.45$) to the 17 pose keypoints so the green skeletal overlay glides smoothly without high-FPS detector vibration.
* **3D Wall Target Grid, 2D Homography Mini-Map & Live Speed Chart:** Draws the perspective target grid on the wall (flashing green for $0.25\text{ s}$ on impact), pins color-coded landing markers (**Cyan = Forehand**, **Orange = Backhand**), projects normalized $(u, v)$ landing coordinates onto the top-right 2D mini-map, and builds a live bottom-right shot speed bar chart.
* **Hardware H.264 Encoding (`avc1`):** Encodes smooth H.264 `.mp4` streams at the same FPS as input for stutter-free playback across all media players and browsers.

---

## 6. How to Run the Pipeline (Command-Line Guide)

Make sure your Conda environment is active (`conda activate stride`) and you are in `D:\Pro\stride-tennis`.

### Option A: One-Command Master Pipeline (`run_pipeline.py`)

`run_pipeline.py` automatically selects `models/stride_ball_racket_best.pt` whenever it exists (falling back to `models/yolo26s.pt`) and defaults to a `7.0 m` nominal baseline (`--wall-dist 7.0`), so passing `--det-weights` and `--wall-dist` is optional.

**1. First Run on a Video (Interactive Wall Click + Full GPU Cache + Render):**
```powershell
python run_pipeline.py --video data/raw_videos/sample.mp4 --wall-dist 7.0
```
* **What happens on Pass 0:** A window pops up showing Frame 0. Click the **4 corners of your wall target zone** in clockwise order (**1: Top-Left**, **2: Top-Right**, **3: Bottom-Right**, **4: Bottom-Left**), then press **`Enter`** or **`Space`** (press **`r`** to reset if you misclick).

**2. Fast Re-Run Using Cached Detections (Skips GPU Pass):**
Once `cache/{clip}_detections.json` exists, running the exact same command skips GPU inference automatically and finishes in $\approx 25\text{--}35\text{ seconds}$:
```powershell
python run_pipeline.py --video data/raw_videos/sample2.mp4
```

**3. Instant Math & Biomechanics Tuning (Skips Video Rendering — Takes $< 5\text{ seconds}$):**
```powershell
python run_pipeline.py --video data/raw_videos/sample2.mp4 --skip-render
```

**4. Force Re-Selecting the 4 Wall Target Corners:**
```powershell
python run_pipeline.py --video data/raw_videos/sample2.mp4 --reset-wall
```

**5. Force Re-Running GPU Inference (e.g., After Fine-Tuning New Weights):**
```powershell
python run_pipeline.py --video data/raw_videos/sample2.mp4 --rerun-cache
```

### Option B: Running Individual Stage Scripts Manually
If you want to inspect or debug one pass at a time:
```powershell
# Pass 0 & Pass 1: Wall corner selection + batched GPU caching
python src/01_setup_and_cache.py --video data/raw_videos/sample.mp4 --det-weights models/stride_ball_racket_best.pt

# Pass 2A: Static suppression, Kalman tracking, ballistic event detection & diagnostic plot
python src/02_track_and_detect_events.py --video data/raw_videos/sample.mp4

# Pass 2B: Drift-decoupled calibration, dynamic player depth & 4-signature biomechanical analysis
python src/03_calibrate_and_analyze.py --video data/raw_videos/sample.mp4 --wall-dist 7.0 --handedness right

# Pass 3: Render 1080p AR video & telemetry HUD
python src/04_render_ar_video.py --video data/raw_videos/sample.mp4
```

---

## 7. Custom Detector Fine-Tuning Guide (`05_sample_and_finetune.py`)

Pretrained COCO weights (`yolo26s.pt`) often miss motion-blurred balls near racket impact or confuse white shoes with tennis balls. Fine-tuning across frames sampled at $2\text{ FPS}$ for $45\text{ epochs}$ (`--batch 2`) on stretched $1024 \times 1024$ frames achieves **$0.945\text{ mAP50}$ ($0.762\text{ mAP50-95}$, $97.5\%$ precision, $94.7\%$ recall)** on `tennis-ball` and **$0.832\text{ mAP50}$ ($93.6\%$ precision, $78.9\%$ recall)** on `tennis-racket`.

### Step 7.1: Sample Frames at 2 FPS & Auto-Label (`--mode sample`)
Consecutive $60\text{ FPS}$ frames are nearly identical; sampling at $2\text{ FPS}$ captures distinct ball positions while pre-labeling boxes and dropping static wall marks automatically:
```powershell
python src/05_sample_and_finetune.py --mode sample --videos data/raw_videos/sample.mp4 data/raw_videos/sample2.mp4
```

### Step 7.2: Interactive OpenCV Label Review (`--mode review`)
Opens a fast annotation GUI so you can draw boxes on motion-blurred balls missed by the pretrained model:
```powershell
python src/05_sample_and_finetune.py --mode review
```
* **Keyboard & Mouse Controls inside the Review Window:**
  * **`m` key:** Jump directly to the next frame missing a ball (`MISSING BALL` red banner).
  * **Left-Click & Drag:** Draw a green `tennis-ball` box (automatically replaces any old ball box on that frame).
  * **Right-Click & Drag:** Draw an orange `tennis-racket` box.
  * **`c` key:** Clear the ball box on the current frame.
  * **`d` key:** Undo/delete the last drawn box.
  * **`Space` / `Enter` / `n`:** Save labels and advance to the next frame.
  * **`p` key:** Save labels and go back to the previous frame.
  * **`q` / `ESC`:** Save all changes and exit.

### Step 7.3: Train at $1024 \times 1024$ Stretched Resolution (`--mode train`)
`05_sample_and_finetune.py` clears `data/dataset/` (`shutil.rmtree`) before each $80\%$ train / $20\%$ val split to prevent train/val data leakage, explicitly stretches every copied train/val frame to $1024 \times 1024$ via `cv2.resize` (because Ultralytics `rect=False` alone still letterboxes widescreen frames) while keeping normalized YOLO `.txt` labels invariant, fine-tunes `yolo26s.pt` (`mosaic=0.0`, `amp=False` for GTX 1650 stability), and automatically copies the winning `best.pt` checkpoint into `models/stride_ball_racket_best.pt`:
```powershell
python src/05_sample_and_finetune.py --mode train --epochs 45 --batch 2
```
Once finished, refresh your detection cache and re-run the pipeline:
```powershell
python run_pipeline.py --video data/raw_videos/sample2.mp4 --rerun-cache
```

---

## 8. Understanding the Output Files

Every pipeline run produces four synchronized artifacts inside `outputs/` and `cache/`:

1. **`outputs/{clip}_annotated.mp4`:** Full $1080\text{p}$ AR video (same FPS as input) featuring:
   * **3D Perspective Wall Target Grid:** Flashes green on wall impact and pins numbered, color-coded landing markers (**Cyan = Forehand**, **Orange = Backhand**).
   * **Top-Left Telemetry Card:** Live stroke counter, Forehand/Backhand split, last shot estimated speed ($\text{km/h}$, clipped to $16\text{--}115\text{ km/h}$), knee angle ($^\circ$), contact spacing ratio, and live coaching cue.
   * **Top-Right 2D Wall Target Mini-Map:** Warps wall impacts via $H_{\text{wall}}$ onto a flat square showing shot clustering as the wall sees it.
   * **Bottom-Right Live Speed Bar Chart:** Plots each shot's estimated outbound speed in $\text{km/h}$ as bars build across the clip.
2. **`outputs/{clip}_diagnostics.png`:** A 3-panel scientific verification chart:
   * *Panel 1:* Kalman-tracked vertical ball trajectory $c_y(t)$ (inverted so top $=$ near wall, bottom $=$ near racket).
   * *Panel 2:* Smoothed 1D Depth-Proximity wave $P(t) = z_y + z_d$ with red markers on validated racket strokes and blue markers on validated wall impacts.
   * *Panel 3:* Autocorrelation curve showing the dynamically detected rally period peak $T_{\text{rally}}$.
3. **`outputs/{clip}_metrics.csv`:** Spreadsheet containing per-shot telemetry (`shot_number`, `stroke_time_sec`, `impact_time_sec`, `flight_time_sec`, `audio_verified`, `stroke_type`, `speed_kmh` *[estimated, clipped to 16–115 km/h]*, `player_to_wall_dist_m`, `z_racket_stroke_m`, `wall_target_uv`, `inside_target_quad`, `unit_turn_ratio`, `rel_spacing_ratio`, `knee_angle_deg`, `posture_note`).
4. **`cache/{clip}_analysis.json`:** Complete structured JSON output including drift-decoupled camera focal length $f$, median ball sizes, stationary wall depth ($Z_{\text{wall}}$), per-stroke dynamic player-to-wall distances (`dynamic_wall_dist_min_m` to `dynamic_wall_dist_max_m`), and anthropometric player height/spine depth sanity-check metrics (`z_spine_anthro_check_m`, `z_player_crouched_check_m`).

---

## 9. Troubleshooting & Common Questions

* **Why did `[libopenh264] Unable to create encoder` appear in the terminal?**
  * This is a harmless C++ message from OpenCV checking its bundled FFmpeg backend before switching to Windows Media Foundation (`CAP_MSMF`). As long as you see `[Pass 3] Initialized VideoWriter with codec: 'avc1'`, hardware H.264 encoding is active.
* **Why does `Audio-Visual Fused Contacts` show `0/N [VIS-ONLY]`?**
  * If your input `.mp4` has no audio stream (muted clip), `extract_audio_onsets()` safely catches the empty stream and falls back $100\%$ to 3-point parabolic visual sub-frame interpolation (`[VIS-ONLY]`) without crashing.
* **How do I adjust the speed calibration if the player stood closer or farther from the wall?**
  * Pass 2B automatically tracks per-stroke forward and backward footwork around the nominal baseline (`--wall-dist`, default `7.0` m), while global speed scale anchors to that baseline value. Measure or estimate the player's nominal baseline distance to the wall (e.g., `--wall-dist 6.5` or `--wall-dist 7.5`) and run `python run_pipeline.py --video data/raw_videos/sample.mp4 --wall-dist 6.5 --skip-render`—it recalculates all speeds in $< 5\text{ seconds}$ with `--skip-render` using your cached detections.