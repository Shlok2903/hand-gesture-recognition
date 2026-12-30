
import cv2
import mediapipe as mp


class HandDetector:

    def __init__(
        self,
        model_path="hand_landmarker.task",
        num_hands=2,
        running_mode="IMAGE"
    ):

        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = mp.tasks.vision.HandLandmarker
        self.HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        self.RunningMode = mp.tasks.vision.RunningMode

        # Store selected running mode
        self.running_mode = running_mode.upper()

        if self.running_mode == "IMAGE":
            mode = self.RunningMode.IMAGE

        elif self.running_mode == "VIDEO":
            mode = self.RunningMode.VIDEO

        else:
            raise ValueError(
                "running_mode must be either IMAGE or VIDEO"
            )

        options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(
                model_asset_path=model_path
            ),

            running_mode=mode,
            num_hands=num_hands,

            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3
        )

        self.detector = self.HandLandmarker.create_from_options(
            options
        )

        print(f"HandDetector initialized in {self.running_mode} mode.")

    def detect(self, image, timestamp_ms=None):

        height, width = image.shape[:2]

        # Convert BGR image to RGB
        rgb_image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Convert to MediaPipe image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_image
        )

        # IMAGE mode
        if self.running_mode == "IMAGE":

            result = self.detector.detect(mp_image)

        # VIDEO mode
        else:

            if timestamp_ms is None:
                raise ValueError(
                    "timestamp_ms is required in VIDEO mode"
                )

            result = self.detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

        detected_hands = []

        # Convert normalized coordinates to pixel coordinates
        for hand_landmarks in result.hand_landmarks:

            points = []

            for landmark in hand_landmarks:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

            detected_hands.append(points)

        return detected_hands

    def close(self):

        self.detector.close()

        print("HandDetector closed.")
