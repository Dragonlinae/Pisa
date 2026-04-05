# Osu catch game using mediapipe face detection
import math
import mediapipe as mp
import cv2
import time
from random import random

debug = False

BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
FaceDetectorResult = mp.tasks.vision.FaceDetectorResult
VisionRunningMode = mp.tasks.vision.RunningMode

facebounds = None

notes = []
inbasket = []
isRunning = True
image = None
score = 0
facelosttime = 0
basketrot = 0
basketrotvel = 0
basketonhead = True

basket_img = cv2.imread("sprites/basket.png", cv2.IMREAD_UNCHANGED)
basket_img = cv2.resize(basket_img, (100, 100), interpolation=cv2.INTER_AREA)
fruits_img = []
for i in range(1, 12):
    fruit_img = cv2.imread(f"sprites/f{i}.png", cv2.IMREAD_UNCHANGED)
    fruit_img = cv2.resize(fruit_img, (50, 50), interpolation=cv2.INTER_AREA)
    fruits_img.append(fruit_img)


def rotate_point(x, y, cx, cy, angle):
    s = math.sin(angle)
    c = math.cos(angle)

    # Translate point back to origin:
    x -= cx
    y -= cy

    # Rotate point
    x_new = x * c - y * s
    y_new = x * s + y * c

    # Translate point back:
    x_new += cx
    y_new += cy
    return int(x_new), int(y_new)


def overlay_rgba(background, sprite_rgba, x, y, rot=0):
    # Rotate the sprite if needed
    if rot != 0:
        M = cv2.getRotationMatrix2D(
            (sprite_rgba.shape[1] // 2, sprite_rgba.shape[0] // 2),
            math.degrees(rot),
            1,
        )
        sprite_rgba = cv2.warpAffine(
            sprite_rgba,
            M,
            (sprite_rgba.shape[1], sprite_rgba.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
    h, w = sprite_rgba.shape[:2]
    bg_h, bg_w = background.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(bg_w, x + w)
    y2 = min(bg_h, y + h)

    if x1 >= x2 or y1 >= y2:
        return

    sx1 = x1 - x
    sy1 = y1 - y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    sprite_crop = sprite_rgba[sy1:sy2, sx1:sx2]

    if sprite_crop.shape[2] == 4:
        alpha = sprite_crop[:, :, 3:4] / 255.0
        background[y1:y2, x1:x2] = (
            alpha * sprite_crop[:, :, :3] + (1.0 - alpha) * background[y1:y2, x1:x2]
        ).astype(background.dtype)
    else:
        background[y1:y2, x1:x2] = sprite_crop[:, :, :3]


def reset_game():
    global facebounds, notes, inbasket, score, facelosttime, basketrot, basketrotvel, basketonhead
    facebounds = None
    notes = []
    inbasket = []
    score = 0
    facelosttime = 0
    basketrot = 0
    basketrotvel = 0
    basketonhead = True


def play_game(result: FaceDetectorResult, output_image: mp.Image, timestamp_ms: int):
    # print("face detector result: {}".format(result))
    global facebounds, image, notes, inbasket, score, facelosttime, basketrot, basketrotvel, basketonhead

    if basketonhead:
        # Randomly add a note every 30 frames
        if random() < 0.033:
            note_type = int(random() * len(fruits_img))
            note_x = int(random() * (image.shape[1] - 50))
            notes.append({"type": note_type, "x": note_x, "y": 0})

        if (not result.detections) or len(result.detections) == 0:
            # print("No face detected.")
            facelosttime += 1
            if (
                facelosttime > 5
            ):  # If no face is detected for more than 5 frames, reset the game
                facebounds = None
        else:
            facelosttime = 0
            result.detections.sort(
                key=lambda x: x.bounding_box.width * x.bounding_box.height, reverse=True
            )
            if facebounds is not None:
                old_center_x = facebounds.origin_x + facebounds.width // 2
                new_center_x = (
                    result.detections[0].bounding_box.origin_x
                    + result.detections[0].bounding_box.width // 2
                )
                basketrotvel += pow(
                    (new_center_x - old_center_x) * 0.01, 3
                )  # Add some rotation based on horizontal movement

            facebounds = result.detections[0].bounding_box

        basketrotvel += basketrot * 0.001
        if basketrotvel * basketrot < 0:
            basketrot += basketrotvel
        else:
            basketrot += basketrotvel * max(1.0, len(inbasket) * 0.05 + 0.1)
        # basketrot = 0
        if facebounds is not None:
            # Draw the face detections on the output image.
            if debug:
                cv2.rectangle(
                    image,
                    (facebounds.origin_x, facebounds.origin_y),
                    (
                        facebounds.origin_x + facebounds.width,
                        facebounds.origin_y + facebounds.height,
                    ),
                    (0, 255, 0),
                    2,
                )

            # Draw sprites/basket.png here based on the facebounds
            basketpos = (
                facebounds.origin_x + facebounds.width // 2 - basket_img.shape[1] // 2,
                facebounds.origin_y - basket_img.shape[0] + 10,
            )
            for note in inbasket[::-1]:
                fruit_img = fruits_img[note["type"]]
                temp_notepos = rotate_point(
                    basketpos[0] + note["x"] + basket_img.shape[1] // 2,
                    basketpos[1] + note["y"] + basket_img.shape[0] // 2,
                    facebounds.origin_x + facebounds.width // 2,
                    facebounds.origin_y + facebounds.height // 2,
                    -basketrot,
                )

                overlay_rgba(
                    image,
                    fruits_img[note["type"]],
                    temp_notepos[0] - fruit_img.shape[1] // 2,
                    temp_notepos[1] - fruit_img.shape[0] // 2,
                    basketrot,
                )

            temp_basketpos = rotate_point(
                basketpos[0] + basket_img.shape[1] // 2,
                basketpos[1] + basket_img.shape[0] // 2,
                facebounds.origin_x + facebounds.width // 2,
                facebounds.origin_y + facebounds.height // 2,
                -basketrot,
            )
            overlay_rgba(
                image,
                basket_img,
                temp_basketpos[0] - basket_img.shape[1] // 2,
                temp_basketpos[1] - basket_img.shape[0] // 2,
                basketrot,
            )
            # debug: draw the bounding box of the basket
            if debug:
                cv2.rectangle(
                    image,
                    basketpos,
                    (
                        basketpos[0] + basket_img.shape[1],
                        basketpos[1] + basket_img.shape[0],
                    ),
                    (255, 0, 0),
                    2,
                )
            for note in notes:
                # Check for collision with basket
                if (
                    basketpos[0] < note["x"] < basketpos[0] + basket_img.shape[1]
                    and basketpos[1] < note["y"] < basketpos[1] + basket_img.shape[0]
                ):
                    notes.remove(note)
                    note["x"] = int(
                        random() * 50 - 25
                    )  # Randomize the note's position in the basket
                    note["y"] = int(
                        inbasket[-1]["y"] - random() * 10 if inbasket else -10
                    )  # Stack the notes in the basket
                    inbasket.append(note)
                    global score
                    score += 1

        for note in notes[:]:
            note["y"] += 5  # Move the note down
            if note["y"] > image.shape[0]:  # Remove notes that fall off the screen
                notes.remove(note)
            fruit_img = fruits_img[note["type"]]
            overlay_rgba(
                image,
                fruit_img,
                note["x"] - fruit_img.shape[1] // 2,
                note["y"] - fruit_img.shape[0] // 2,
            )

        cv2.putText(
            image,
            f"Score: {score}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        if (basketrot > 1.5 or basketrot < -1.5) and basketonhead:
            basketonhead = False
            cv2.putText(
                image,
                "You dropped the basket!",
                (image.shape[1] // 2 - 150, image.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )
        # scale to full screen
        width = image.shape[1]
        height = image.shape[0]
        target_width = 1080
        target_height = int(image.shape[0] * (target_width / image.shape[1]))
        scaled_image = cv2.resize(image, (target_width, target_height))
        cv2.imshow("Osu Catch", scaled_image)
    if cv2.waitKey(5) & 0xFF == 27:
        global isRunning
        isRunning = False
    if cv2.waitKey(5) & 0xFF == ord("r"):
        reset_game()


if __name__ == "__main__":
    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path="./blaze_face_full_range.tflite"),
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=play_game,
    )
    with FaceDetector.create_from_options(options) as detector:
        # Continuously capture images from the webcam and feed them into the face detector:
        # Set larger resolution for better detection (if supported by the webcam)
        cap = cv2.VideoCapture(0)
        while cap.isOpened() and isRunning:
            success, image = cap.read()
            image = cv2.flip(
                image, 1
            )  # Mirror the image for a more natural webcam experience
            if not success:
                # print("Ignoring empty camera frame.")
                continue
            numpy_frame_from_opencv = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB, data=numpy_frame_from_opencv
            )
            detector.detect_async(mp_image, int(time.time() * 1000))
        cap.release()
    cv2.destroyAllWindows()
