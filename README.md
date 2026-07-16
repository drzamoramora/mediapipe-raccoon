# MediaPipe Face Tracking Demo

A small Python demo built on Google's MediaPipe Face Landmarker that opens three
windows at once, all driven by the same webcam feed and the same per-frame face
detection: a simple nose-tip tracker, a full 3D face mesh, and a 3D raccoon-head
augmented reality (AR) avatar that mirrors the user's facial expressions in real
time.

The goal of this project is to illustrate, with working code, the progression
from basic landmark tracking to full facial-expression-driven 3D character
animation, using a single, well-understood machine learning pipeline.

## Introduction

Face tracking is the process of locating a face in an image or video stream and
identifying specific reference points on it (eyes, nose, mouth, jawline, and so
on), frame by frame. Once those points are known, they can be used to draw
overlays, drive animations, measure expressions, or estimate head pose and
orientation in 3D space.

This project uses [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker),
an open-source framework from Google for building real-time perception
pipelines (face, hand, and body tracking, object detection, and more). MediaPipe
ships pretrained models that run efficiently on CPU, which is what makes a demo
like this possible without a GPU or a cloud service.

## Requirements

- Windows 10/11 with a working webcam
- Python 3.10 (the bundled `face_landmarker.task` model and the pinned
  dependency versions in `requirements.txt` were validated against this
  version)
- The two asset files already included in this repository:
  - `face_landmarker.task` — the MediaPipe Face Landmarker model bundle
  - `raccoon_head.glb` — the 3D raccoon head model used by the AR window

## Setup

Open a PowerShell terminal in the project folder and run:

```powershell
# 1. Create a virtual environment
python -m venv venv

# 2. Activate it
.\venv\Scripts\Activate.ps1

# 3. Install the required Python libraries
pip install -r requirements.txt
```

If PowerShell blocks the activation script with an execution-policy error, run
this once (in the same PowerShell session) and try activating again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

## Running the demo

With the virtual environment activated:

```powershell
python main.py
```

Three windows will open at the same time:

- **Nose Tip** — a single red dot tracking the tip of the nose
- **Face Mesh** — the full 3D face mesh overlay
- **Raccoon Head AR** — the 3D raccoon head avatar

### Controls

| Key | Effect |
|-----|--------|
| `Esc` | Closes all three windows and exits the program |
| `[` | Shrinks the raccoon head (if it looks too large for your face) |
| `]` | Grows the raccoon head (if it looks too small for your face) |

## What each window shows

### Window 1 — Nose Tip

![Nose tip tracking window](imgs/window1.png)

This is the simplest form of face tracking: out of the hundreds of points
MediaPipe detects on the face, the code reads the coordinates of a single
point — the tip of the nose — and draws a red dot at that position on every
frame. It is a minimal example of how raw landmark coordinates (normalized
`x`, `y` values between 0 and 1) get converted into pixel positions on the
video frame.

### Window 2 — Face Mesh

![Full face mesh window](imgs/window2.png)

This window renders MediaPipe's complete facial mesh: **478 individual 3D
landmark points** connected into a dense triangular mesh (the grey web
covering the whole face), plus separate highlighted contours for the eyes,
eyebrows, and lips. These 478 points include the 468 points of the base face
mesh plus 10 additional points that track the irises. Each point carries an
`(x, y, z)` position, so the mesh is a genuine 3D surface, not just a flat
overlay — it subtly changes shape with head rotation and perspective.

### Window 3 — Raccoon Head AR

![Raccoon head AR window](imgs/window3.png)

This window is the most complete demonstration: a 3D raccoon head model
(`raccoon_head.glb`) is rendered on top of the video feed using OpenGL, and
posed every frame using MediaPipe's estimated **head pose** (position and
rotation in 3D space), so it follows the user's head as it moves and turns.
On top of that, the model reacts to the user's facial expressions: MediaPipe
also outputs **blendshape scores** — ARKit-style values such as
`eyeBlinkLeft`, `eyeBlinkRight`, `mouthSmileLeft`, `mouthSmileRight`, and
`jawOpen` — which are used to drive the raccoon model's own morph targets, so
the raccoon blinks, smiles, and opens its mouth along with the user.

## How it works (technical overview)

All three windows are driven by a single detector, `MediaPipe FaceLandmarker`,
run once per captured frame in `main.py`. Each detection produces three
outputs that the rest of the program consumes:

1. **Face landmarks** — 478 normalized 3D points, used directly for the nose
   dot (window 1) and the mesh overlay (window 2).
2. **Facial transformation matrix** — a 4x4 matrix describing the head's
   position and orientation in camera space, used to pose the raccoon model
   (window 3) via OpenGL (`raccoon_glb.py`).
3. **Blendshape scores** — 52 named expression weights, used to animate the
   raccoon model's morph targets (window 3).

`raccoon_glb.py` contains a minimal, dependency-free GLB (binary glTF) parser
and an OpenGL renderer (via `pygame` and `PyOpenGL`) built specifically for
this demo, so the raccoon head can be loaded and animated without pulling in a
full 3D engine.

## About MediaPipe and face tracking

MediaPipe's Face Landmarker is a machine learning pipeline that takes a single
camera frame and, in one pass, returns:

- The 3D positions of 478 points across the face
- A confidence-scored estimate of 52 facial expression blendshapes
- A transformation matrix describing head position and rotation

It runs fast enough for real-time video on ordinary consumer hardware, which
is why it has become a common building block well beyond research settings.

### Common business and industry uses

- **Virtual try-on and e-commerce** — glasses, makeup, and jewelry retailers
  use face landmarks to overlay products realistically on a customer's face
  in a browser or app, without needing a physical fitting.
- **Video conferencing and social media effects** — AR filters, virtual
  backgrounds, and avatar-based video calls (similar in spirit to the raccoon
  demo in this project) rely on the same landmark and blendshape pipeline.
- **Driver and operator monitoring** — automotive and industrial safety
  systems track eye closure, gaze direction, and head pose to detect
  drowsiness or distraction.
- **Telehealth and accessibility tools** — facial expression and eye-tracking
  data can support remote physical therapy assessments, communication aids
  for users with limited mobility, and engagement analysis.
- **Gaming and virtual production** — real-time facial capture drives
  in-game avatars and virtual influencers without specialized motion-capture
  hardware.
- **Biometric liveness checks** — identity verification systems use face
  landmarks and head pose to confirm that a live person, not a photo or
  video, is in front of the camera.

These use cases share the same underlying need this demo illustrates:
turning a live camera feed into precise, structured facial data that other
software can act on in real time.

## Project structure

```
main.py                 Entry point: captures video, runs the detector,
                         and renders the three windows
raccoon_glb.py           GLB model loader and OpenGL renderer for the
                         raccoon head AR avatar
face_landmarker.task     MediaPipe Face Landmarker model bundle
raccoon_head.glb         3D raccoon head model with morph targets
requirements.txt         Pinned Python dependencies
imgs/                    Example screenshots used in this README
```

## Troubleshooting

- **Webcam does not open**: confirm no other application is using the
  camera, and that `cv2.VideoCapture(0)` refers to the correct device index
  if you have more than one camera.
- **Raccoon head looks too big or too small**: use the `[` and `]` keys
  while any window is focused to rescale it live.
- **PowerShell will not run the activation script**: see the execution
  policy note under Setup.
