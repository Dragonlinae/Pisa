import mediapipe as mp
import cv2
import time
import winsound

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
FaceDetectorResult = mp.tasks.vision.FaceDetectorResult
VisionRunningMode = mp.tasks.vision.RunningMode

facebounds = None
facelandmarks = None
facestart = None

playing = False


# Create a face detector instance with the live stream mode:
def print_result(result: FaceDetectorResult, output_image: mp.Image, timestamp_ms: int):
    print("face detector result: {}".format(result))
    global facebounds, facerot, facelandmarks, facestart
    if (not result.detections) or len(result.detections) == 0:
        print("No face detected.")
        facebounds = None
        facerot = None
        facelandmarks = None
        return
    facebounds = result.detections[0].bounding_box
    facelandmarks = result.detections[0].keypoints
    if facestart is None:
        facestart = facebounds
    print(facelandmarks)
    print(facebounds)


options = FaceDetectorOptions(
    base_options=BaseOptions(model_asset_path="./blaze_face_short_range.tflite"),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result,
)
with FaceDetector.create_from_options(options) as detector:
    # Continuously capture images from the webcam and feed them into the face detector:
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Ignoring empty camera frame.")
            continue
        numpy_frame_from_opencv = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=numpy_frame_from_opencv
        )
        detector.detect_async(mp_image, int(time.time() * 1000))

        if facebounds is not None:
            # Draw rotated rectangle around the detected face
            cv2.rectangle(
                image,
                (facebounds.origin_x, facebounds.origin_y),
                (
                    facebounds.origin_x + facebounds.width,
                    facebounds.origin_y + facebounds.height,
                ),
                (255, 0, 0),
                2,
            )
            # Draw landmarks
            for i, landmark in enumerate(facelandmarks):
                cv2.circle(
                    image,
                    (
                        int(landmark.x * image.shape[1]),
                        int(landmark.y * image.shape[0]),
                    ),
                    5,
                    (0, 255, 0),
                    -1,
                )
                # label the landmark
                cv2.putText(
                    image,
                    f"{i}",
                    (
                        int(landmark.x * image.shape[1]) + 5,
                        int(landmark.y * image.shape[0]) - 5,
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )
                print(
                    f"Landmark: ({landmark.x * image.shape[1]}, {landmark.y * image.shape[0]})"
                )

                # Draw the detection point
                detection_point = (
                    int(facebounds.origin_x + facebounds.width / 2),
                    int(facebounds.origin_y + facebounds.height / 2),
                )
                cv2.circle(image, detection_point, 5, (0, 0, 255), -1)

                if (
                    facestart is not None
                    and detection_point[1] - (facestart.origin_y + facestart.height / 2)
                    > 20
                ):
                    cv2.putText(
                        image,
                        "SLOUCHING >:(",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )
                    # Play buzzer sound asynchronously
                    if not playing:
                        playing = True
                        winsound.PlaySound(
                            "buzzer.wav",
                            winsound.SND_FILENAME
                            | winsound.SND_ASYNC
                            | winsound.SND_LOOP,
                        )
                else:
                    if playing:
                        playing = False
                        winsound.PlaySound(None, winsound.SND_PURGE)

        cv2.imshow("MediaPipe Face Detection", image)
        if cv2.waitKey(5) & 0xFF == 27:
            break
        if cv2.waitKey(5) & 0xFF == ord("r"):
            facestart = None
