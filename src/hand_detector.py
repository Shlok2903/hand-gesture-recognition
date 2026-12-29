
import cv2
import mediapipe as mp


class HandDetector:

    def __init__(self, model_path="hand_landmarker.task", num_hands=2):

        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = mp.tasks.vision.HandLandmarker
        self.HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        self.RunningMode = mp.tasks.vision.RunningMode

        options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=self.RunningMode.IMAGE,
            num_hands=num_hands,

            # Detection confidence settings
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3
        )

        self.detector = self.HandLandmarker.create_from_options(options)

    def detect(self, image):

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

        # Detect hands
        result = self.detector.detect(mp_image)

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
