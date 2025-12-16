# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 07:53:56 2025

@author: AlErm
"""

# pose_analyzer.py — класс для анализа позы и отслеживания упражнений

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
from utils import calculate_angle, calculate_angular_velocity, calculate_shannon_entropy

from PIL import Image, ImageDraw, ImageFont
import os

# Глобальная переменная для шрифта (загружаем один раз)
_font = None

def get_font():
    """Загружает шрифт с поддержкой кириллицы."""
    global _font
    if _font is None:
        try:
            # Попробуем загрузить из assets/fonts/DejaVuSans.ttf
            font_path = "assets/fonts/DejaVuSans.ttf"
            # Если запущено из .exe — используем resource_path
            try:
                import sys
                base_path = sys._MEIPASS
            except Exception:
                base_path = "."
            font_path = os.path.join(base_path, font_path)
            _font = ImageFont.truetype(font_path, 30)  # размер 30 пикселей
        except Exception as e:
            print(f"⚠️ Не удалось загрузить шрифт: {e}")
            _font = ImageFont.load_default()  # fallback
    return _font


def draw_text_on_image(image, text, position, color=(0, 255, 0), font_size=24):
    """
    Рисует текст на изображении с помощью PIL (поддержка Unicode).
    image: numpy array (BGR)
    position: (x, y)
    color: (B, G, R) — OpenCV формат
    """
    # Конвертируем BGR в RGB (PIL использует RGB)
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = get_font()

    x, y = position
    # Получаем bounding box с отступом
    bbox = draw.textbbox((x, y), text, font=font)
    padding = 5
    rect_coords = [x - padding, y - padding, bbox[2] + padding, bbox[3] + padding]

    # Чёрный фон
    draw.rectangle(rect_coords, fill=(0, 0, 0))
    # Текст поверх фона
    pil_color = (color[2], color[1], color[0])  # BGR → RGB
    draw.text((x, y), text, fill=pil_color, font=font)

    # Конвертируем обратно в BGR
    result = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    return result


class PoseAnalyzer:
    def __init__(self, exercise_type="pushup"):
        """
        exercise_type: "pushup" или "squat"
        """
        self.exercise_type = exercise_type
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,        # 1 — баланс скорости/точности
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Состояние упражнения
        self.is_up = True          # Изначально "вверху" (руки/ноги выпрямлены)
        self.counter = 0           # Счётчик повторений
        self.feedback = ""         # Текстовая/звуковая обратная связь
        self.angles_history = []   # История углов для энтропии
        self.prev_angles = {}      # Для расчёта скорости: {joint_name: угол}
        self.prev_time = time.time()
        self.feedback_color = (0, 255, 0)  # Цвет рамки: зелёный по умолчанию

        # Лог для CSV: каждый кадр → строка
        self.frame_data_log = []

    def process_frame(self, frame):
        """
        Обрабатывает один кадр (изображение), возвращает:
        - annotated_frame: кадр с наложенным скелетом и информацией
        - data: dict с углами, скоростью, энтропией, счётчиком и т.д.
        """
        # Поворачиваем изображение на 180 градусов (если оно перевёрнуто)
        frame = cv2.rotate(frame, cv2.ROTATE_180)
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb_frame)

        h, w, _ = frame.shape
        data = {
            "timestamp": time.time(),
            "elbow_left_angle": None,
            "elbow_right_angle": None,
            "knee_left_angle": None,
            "knee_right_angle": None,
            "elbow_left_velocity": 0.0,
            "elbow_right_velocity": 0.0,
            "knee_left_velocity": 0.0,
            "knee_right_velocity": 0.0,
            "shannon_entropy": 0.0,
            "counter": self.counter,
            "is_up": self.is_up,
            "feedback": self.feedback
        }

        # По умолчанию — возвращаем исходный кадр
        annotated_frame = frame.copy()

        if results.pose_landmarks:
            # Рисуем скелет
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
            )

            landmarks = results.pose_landmarks.landmark

            # Получаем координаты ключевых точек (нормализованные → в пиксели)
            def get_coords(idx):
                lm = landmarks[idx]
                return (int(lm.x * w), int(lm.y * h))

            try:
                # ——— ОТЖИМАНИЯ: локти — угол между плечо-локоть-запястье ———
                if self.exercise_type == "pushup":
                    # Левый локоть
                    left_shoulder = get_coords(self.mp_pose.PoseLandmark.LEFT_SHOULDER.value)
                    left_elbow = get_coords(self.mp_pose.PoseLandmark.LEFT_ELBOW.value)
                    left_wrist = get_coords(self.mp_pose.PoseLandmark.LEFT_WRIST.value)
                    angle_left = calculate_angle(left_shoulder, left_elbow, left_wrist)

                    # Правый локоть
                    right_shoulder = get_coords(self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
                    right_elbow = get_coords(self.mp_pose.PoseLandmark.RIGHT_ELBOW.value)
                    right_wrist = get_coords(self.mp_pose.PoseLandmark.RIGHT_WRIST.value)
                    angle_right = calculate_angle(right_shoulder, right_elbow, right_wrist)

                    data["elbow_left_angle"] = angle_left
                    data["elbow_right_angle"] = angle_right

                    # Используем средний угол обоих локтей (чтобы компенсировать асимметрию)
                    avg_elbow_angle = (angle_left + angle_right) / 2.0

                    # ——— ЛОГИКА ПОДСЧЁТА ———
                    curr_time = time.time()
                    dt = curr_time - self.prev_time

                    # Скорости
                    vel_left = calculate_angular_velocity(
                        self.prev_angles.get("elbow_left", angle_left),
                        angle_left,
                        dt
                    )
                    vel_right = calculate_angular_velocity(
                        self.prev_angles.get("elbow_right", angle_right),
                        angle_right,
                        dt
                    )
                    data["elbow_left_velocity"] = vel_left
                    data["elbow_right_velocity"] = vel_right

                    # Обновляем историю и предыдущие углы
                    self.angles_history.append(avg_elbow_angle)
                    self.prev_angles["elbow_left"] = angle_left
                    self.prev_angles["elbow_right"] = angle_right
                    self.prev_time = curr_time

                    # Энтропия (берём последние 30 углов)
                    recent_angles = self.angles_history[-30:]
                    data["shannon_entropy"] = calculate_shannon_entropy(recent_angles)

                    # Состояние: "вверху" = угол > 150° (почти выпрямлено)
                    if avg_elbow_angle > 150:
                        self.is_up = True
                        self.feedback_color = (0, 255, 0)  # Зелёный — норма
                    # "Внизу" = угол < 90°
                    elif avg_elbow_angle < 90 and self.is_up:
                        self.counter += 1
                        self.is_up = False
                        self.feedback = "✅ Повтор засчитан!"
                        self.feedback_color = (0, 255, 0)  # Зелёный — успех
                    # Пользователь начал подниматься, но не дошёл до 90° → предупреждение
                    elif avg_elbow_angle < 150 and avg_elbow_angle > 90 and not self.is_up:
                        # Команда "Ниже!" — только если угол увеличивается после 120°
                        if self.prev_angles.get("elbow_left", angle_left) < avg_elbow_angle and \
                           self.prev_angles.get("elbow_right", angle_right) < avg_elbow_angle and \
                           avg_elbow_angle > 120:
                            self.feedback = "⚠️ Ниже!"  # Только для внутреннего использования
                            self.feedback_color = (0, 0, 255)  # Красный — команда "Ниже!"
                        else:
                            self.feedback = ""
                            self.feedback_color = (0, 255, 0)  # Зелёный — норма
                    else:
                        self.feedback = ""
                        self.feedback_color = (0, 255, 0)  # Зелёный — норма
                        
                        
                        
                        
                    # Наложение текста на кадр
                    annotated_frame = draw_text_on_image(
                        annotated_frame,
                        f"Локти: \n {angle_left:.1f}° / {angle_right:.1f}°",
                        (10, 70),
                        (255, 255, 0)  # желтый цвет (BGR)
                    )

                    # Окрашиваем рамку "Повторы" в красный, если нужно сказать "Ниже!"
                    annotated_frame = draw_text_on_image(
                        annotated_frame,
                        f"Повторы: {self.counter}",
                        (10, 30),
                        self.feedback_color  # ← цвет меняется в зависимости от состояния
                    )

                    # Выводим только "✅ Повтор засчитан!" — без "⚠️ Ниже!" на экране
                    if "✅" in self.feedback:
                        annotated_frame = draw_text_on_image(
                            annotated_frame,
                            self.feedback,
                            (10, 90),
                            (0, 255, 0)  # зелёный
                        )

                # ——— ПРИСЕДАНИЯ: колени — угол между бедро-колено-голень ———
                elif self.exercise_type == "squat":
                    # Левое колено
                    left_hip = get_coords(self.mp_pose.PoseLandmark.LEFT_HIP.value)
                    left_knee = get_coords(self.mp_pose.PoseLandmark.LEFT_KNEE.value)
                    left_ankle = get_coords(self.mp_pose.PoseLandmark.LEFT_ANKLE.value)
                    angle_left = calculate_angle(left_hip, left_knee, left_ankle)

                    # Правое колено
                    right_hip = get_coords(self.mp_pose.PoseLandmark.RIGHT_HIP.value)
                    right_knee = get_coords(self.mp_pose.PoseLandmark.RIGHT_KNEE.value)
                    right_ankle = get_coords(self.mp_pose.PoseLandmark.RIGHT_ANKLE.value)
                    angle_right = calculate_angle(right_hip, right_knee, right_ankle)

                    data["knee_left_angle"] = angle_left
                    data["knee_right_angle"] = angle_right

                    avg_knee_angle = (angle_left + angle_right) / 2.0

                    # Скорости
                    curr_time = time.time()
                    dt = curr_time - self.prev_time
                    vel_left = calculate_angular_velocity(
                        self.prev_angles.get("knee_left", angle_left),
                        angle_left,
                        dt
                    )
                    vel_right = calculate_angular_velocity(
                        self.prev_angles.get("knee_right", angle_right),
                        angle_right,
                        dt
                    )
                    data["knee_left_velocity"] = vel_left
                    data["knee_right_velocity"] = vel_right

                    self.angles_history.append(avg_knee_angle)
                    self.prev_angles["knee_left"] = angle_left
                    self.prev_angles["knee_right"] = angle_right
                    self.prev_time = curr_time

                    recent_angles = self.angles_history[-30:]
                    data["shannon_entropy"] = calculate_shannon_entropy(recent_angles)

                    # Логика: вверху — угол > 160°, внизу — < 90°
                    if avg_knee_angle > 160:
                        self.is_up = True
                        self.feedback_color = (0, 255, 0)  # Зелёный — норма
                    elif avg_knee_angle < 90 and self.is_up:
                        self.counter += 1
                        self.is_up = False
                        self.feedback = "✅ Повтор засчитан!"
                        self.feedback_color = (0, 255, 0)  # Зелёный — успех
                    elif avg_knee_angle < 160 and avg_knee_angle > 90 and not self.is_up:
                        # Команда "Ниже!" — только если угол увеличивается после 120°
                        if self.prev_angles.get("knee_left", angle_left) < avg_knee_angle and \
                           self.prev_angles.get("knee_right", angle_right) < avg_knee_angle and \
                           avg_knee_angle > 120:
                            self.feedback = "⚠️ Ниже!"  # Только для внутреннего использования
                            self.feedback_color = (0, 0, 255)  # Красный — команда "Ниже!"
                        else:
                            self.feedback = ""
                            self.feedback_color = (0, 255, 0)  # Зелёный — норма
                    else:
                        self.feedback = ""
                        self.feedback_color = (0, 255, 0)  # Зелёный — норма

                    annotated_frame = draw_text_on_image(
                        annotated_frame,
                        f"Колени: \n {angle_left:.1f}° / {angle_right:.1f}°",
                        (10, 80),
                        (255, 255, 0)  # желтый цвет (BGR)
                    )

                    annotated_frame = draw_text_on_image(
                        annotated_frame,
                        f"Повторы: {self.counter}",
                        (10, 30),
                        self.feedback_color  # ← цвет меняется в зависимости от состояния
                    )

                    # Выводим только "✅ Повтор засчитан!" — без "⚠️ Ниже!" на экране
                    if "✅" in self.feedback:
                        annotated_frame = draw_text_on_image(
                            annotated_frame,
                            self.feedback,
                            (10, 90),
                            (0, 255, 0)  # зелёный
                        )

            except Exception as e:
                print(f"⚠️ Ошибка при расчёте углов: {e}")

        # Сохраняем данные кадра в лог
        self.frame_data_log.append(data)
        return annotated_frame, data

    def get_summary_stats(self):
        """
        Возвращает сводку для PDF: средние углы, скорости, энтропия, макс/мин и т.д.
        """
        if not self.frame_data_log:
            return {}

        df = pd.DataFrame(self.frame_data_log)
        # Убираем None
        elbow_left = df["elbow_left_angle"].dropna()
        elbow_right = df["elbow_right_angle"].dropna()
        knee_left = df["knee_left_angle"].dropna()
        knee_right = df["knee_right_angle"].dropna()
        entropy_vals = df["shannon_entropy"].dropna()

        summary = {
            "total_reps": self.counter,
            "avg_elbow_left": elbow_left.mean() if not elbow_left.empty else 0,
            "avg_elbow_right": elbow_right.mean() if not elbow_right.empty else 0,
            "avg_knee_left": knee_left.mean() if not knee_left.empty else 0,
            "avg_knee_right": knee_right.mean() if not knee_right.empty else 0,
            "avg_entropy": entropy_vals.mean() if not entropy_vals.empty else 0,
            "max_entropy": entropy_vals.max() if not entropy_vals.empty else 0,
            "min_entropy": entropy_vals.min() if not entropy_vals.empty else 0,
            "frame_count": len(self.frame_data_log)
        }
        return summary

    def reset(self):
        """Сброс счётчика и состояния для нового подхода."""
        self.is_up = True
        self.counter = 0
        self.feedback = ""
        self.feedback_color = (0, 255, 0)
        self.angles_history = []
        self.prev_angles = {}
        self.prev_time = time.time()
        self.frame_data_log = []