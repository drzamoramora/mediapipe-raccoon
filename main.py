import os

import cv2
import mediapipe as mp
import numpy as np
import pygame
import time

from mediapipe.framework.formats import landmark_pb2
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

from raccoon_glb import RaccoonModel, RaccoonRenderer

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

NOSE_TIP = 4
LEFT_FACE_EDGE, RIGHT_FACE_EDGE = 234, 454

# The raccoon head is sized off the measured cheek-to-cheek face width, which
# is narrower than the whole head (forehead/hair/ears included) - this factor
# grows it beyond a bare face-width match so it reads as a full head covering
# rather than a face mask. Tune to taste; '[' / ']' scale further at runtime.
HEAD_COVERAGE_FACTOR = 1.80

RACCOON_GLB_PATH = "raccoon_head.glb"
FACE_LANDMARKER_MODEL_PATH = "face_landmarker.task"

NOSE_WINDOW = 'Nose Tip'
MESH_WINDOW = 'Face Mesh'
WINDOW_GAP = 20


def landmarks_to_pb2(landmarks):
    """Wrap FaceLandmarker's plain-dataclass landmarks (which lack the
    protobuf HasField() method mp_drawing.draw_landmarks relies on) into a
    real NormalizedLandmarkList so the legacy drawing helpers can consume them.
    Deliberately omits visibility/presence rather than using lm.to_pb2():
    FaceLandmarker fills those with explicit 0.0 (not None), and 0.0 reads as
    "set and below the library's 0.5 visibility threshold", which makes
    draw_landmarks silently discard every landmark and draw nothing."""
    return landmark_pb2.NormalizedLandmarkList(landmark=[
        landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z) for lm in landmarks])


def main():
    print("Initializing MediaPipe Face Landmarker for AR face tracking...")
    print("Please note: For real-time webcam access in Google Colab, you would typically need a more involved setup")
    print("using JavaScript to capture frames, or run this code in a local Python environment.")
    print("The `cv2.VideoCapture(0)` line below is for local execution.")
    print("In Colab, this might not open the webcam correctly without additional libraries/JS.")
    print("If running locally, press 'Esc' to exit the video stream.")

    # Initialize webcam
    cap = cv2.VideoCapture(0)  # Attempt to access default webcam

    if not cap.isOpened():
        print("\nWarning: Could not open webcam stream using cv2.VideoCapture(0).")
        print("This is common in Google Colab. To test Face Mesh, you can:")
        print("1. Run this code in a local Python environment with a webcam.")
        print("2. Replace `cap = cv2.VideoCapture(0)` with `cap = cv2.VideoCapture('path/to/your/video.mp4')`")
        print("   to process a video file.")
        print("3. For full Colab webcam integration, more advanced JavaScript interaction is required (see notes below).")
        # Exit if webcam cannot be opened
        return

    print("Webcam opened successfully. Processing video stream...")
    print("Three windows will open at once: 'Nose Tip', 'Face Mesh', and the 3D 'Raccoon Head AR' window.")
    print("Press 'Esc' (in any window) to exit. While a window is focused: '[' / ']' rescale the raccoon head.")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    cv2.namedWindow(NOSE_WINDOW)
    cv2.namedWindow(MESH_WINDOW)
    cv2.moveWindow(NOSE_WINDOW, 0, 0)
    cv2.moveWindow(MESH_WINDOW, frame_w + WINDOW_GAP, 0)

    # Positioned before pygame.init() (called inside RaccoonRenderer) so the
    # OpenGL window lands below the two cv2 windows instead of stacking on top.
    os.environ['SDL_VIDEO_WINDOW_POS'] = f"0,{frame_h + 80}"

    model = RaccoonModel(RACCOON_GLB_PATH)
    renderer = RaccoonRenderer(frame_w, frame_h)

    # Passed as raw bytes rather than model_asset_path: MediaPipe's internal
    # resource resolver expects POSIX-style absolute paths and mangles Windows
    # drive-letter paths (e.g. "C:\...") by prepending its own package
    # directory to them, so a plain path string fails to load on Windows.
    with open(FACE_LANDMARKER_MODEL_PATH, 'rb') as f:
        model_asset_buffer = f.read()

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_buffer=model_asset_buffer),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True)

    should_quit = False
    start_time = time.time()
    last_good_scale = 1.0

    try:
        with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
            while not should_quit and cap.isOpened():
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        should_quit = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            should_quit = True
                        elif event.key == pygame.K_LEFTBRACKET:
                            renderer.model_scale = max(0.05, renderer.model_scale * 0.9)
                            print(f"Raccoon model scale: {renderer.model_scale:.3f}")
                        elif event.key == pygame.K_RIGHTBRACKET:
                            renderer.model_scale *= 1.1
                            print(f"Raccoon model scale: {renderer.model_scale:.3f}")

                if should_quit:
                    break

                success, image = cap.read()
                if not success:
                    print("Ignoring empty camera frame.")
                    continue

                # Flip the image horizontally for a mirror effect, and convert to RGB.
                image = cv2.flip(image, 1)
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
                timestamp_ms = int((time.time() - start_time) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                # --- Window 3: 3D raccoon-head AR overlay ---
                renderer.draw_background(rgb_image)
                if (result.face_blendshapes and result.facial_transformation_matrixes
                        and result.face_landmarks):
                    weights = {c.category_name: c.score for c in result.face_blendshapes[0]}
                    model.apply_blendshapes(weights)

                    matrix = result.facial_transformation_matrixes[0]
                    landmarks = result.face_landmarks[0]
                    left, right = landmarks[LEFT_FACE_EDGE], landmarks[RIGHT_FACE_EDGE]
                    measured_face_width_px = np.hypot(
                        (right.x - left.x) * frame_w, (right.y - left.y) * frame_h)

                    # The raccoon_head.glb mesh's own local units don't necessarily
                    # match MediaPipe's internal real-world scale, so rather than
                    # trusting the model matrix's implicit size, we measure the
                    # actual detected face width from the full face mesh each frame
                    # and solve for the scale that makes the raccoon head match it
                    # (scaled up by HEAD_COVERAGE_FACTOR to cover the whole head).
                    auto_scale = renderer.estimate_scale(
                        matrix, model.head_width_reference,
                        measured_face_width_px * HEAD_COVERAGE_FACTOR)
                    if auto_scale is not None:
                        last_good_scale = auto_scale

                    renderer.render(model.meshes, matrix, extra_scale=last_good_scale)
                renderer.flip()

                # --- Windows 1 & 2: nose-tip dot and full face mesh, on the same frame ---
                bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
                nose_image = bgr_image.copy()
                mesh_image = bgr_image.copy()

                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]

                    nose_lm = landmarks[NOSE_TIP]
                    nose_center = (int(nose_lm.x * frame_w), int(nose_lm.y * frame_h))
                    cv2.circle(nose_image, nose_center, 4, (0, 0, 255), -1, cv2.LINE_AA)

                    landmark_list = landmarks_to_pb2(landmarks)
                    mp_drawing.draw_landmarks(
                        image=mesh_image,
                        landmark_list=landmark_list,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles
                        .get_default_face_mesh_tesselation_style())
                    mp_drawing.draw_landmarks(
                        image=mesh_image,
                        landmark_list=landmark_list,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles
                        .get_default_face_mesh_contours_style())

                cv2.imshow(NOSE_WINDOW, nose_image)
                cv2.imshow(MESH_WINDOW, mesh_image)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    should_quit = True
                elif key == ord('['):
                    renderer.model_scale = max(0.05, renderer.model_scale * 0.9)
                    print(f"Raccoon model scale: {renderer.model_scale:.3f}")
                elif key == ord(']'):
                    renderer.model_scale *= 1.1
                    print(f"Raccoon model scale: {renderer.model_scale:.3f}")
    finally:
        renderer.quit()
        cap.release()
        cv2.destroyAllWindows()

    print("\n--- Summary ---")
    print("Ran MediaPipe Face Landmarker once per frame and displayed three simultaneous views:")
    print("a nose-tip dot overlay, the full face mesh/contours overlay, and a 3D raccoon-head AR")
    print("avatar (raccoon_head.glb) posed with MediaPipe's head-pose matrix and animated via its")
    print("ARKit-style morph targets (eyeBlink*, mouthSmile*, jawOpen, ...) driven by the frame's")
    print("face blendshape scores.")


if __name__ == "__main__":
    main()
