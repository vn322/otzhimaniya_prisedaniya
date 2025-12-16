# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 07:50:44 2025

@author: AlErm
"""

# main.py — полноценное приложение с GUI

import sys
import os
import cv2
import time
import pandas as pd
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QComboBox, QPushButton, QFileDialog, QMessageBox, QStackedWidget
)
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread
from pose_analyzer import PoseAnalyzer
from report_generator import (
    save_video_with_overlay, save_csv_report, generate_pdf_report,
    find_best_worst_frames, save_frame_as_image
)
from utils import play_sound

# Создаём папки, если их нет
os.makedirs("assets/sounds", exist_ok=True)
os.makedirs("output", exist_ok=True)

class VideoThread(QThread):
    """Поток для захвата и обработки видео в фоне."""
    change_pixmap_signal = pyqtSignal(QImage)
    update_data_signal = pyqtSignal(dict)
    finished_signal = pyqtSignal()

    def __init__(self, exercise_type="pushup"):
        super().__init__()
        self.exercise_type = exercise_type
        self._run_flag = True
        self.analyzer = PoseAnalyzer(exercise_type)
        self.frames_buffer = []  # Для сохранения видео позже

    def run(self):
        # Используем веб-камеру (0 — встроенная)
        print(f"[DEBUG] VideoThread.run() запущен для {self.exercise_type}")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Не удалось открыть камеру!")
            self.finished_signal.emit()
            return
        print("✅ Камера открыта")

        # Настройка FPS
        cap.set(cv2.CAP_PROP_FPS, 30)
        while self._run_flag:
            ret, frame = cap.read()
            if not ret:
                break

            # Обработка кадра
            annotated_frame, data = self.analyzer.process_frame(frame)

            # Сохраняем кадр для видео-отчёта
            self.frames_buffer.append(annotated_frame.copy())

            # Отправка в GUI
            rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            self.change_pixmap_signal.emit(qt_image)
            self.update_data_signal.emit(data)

            # Проверка на звуковой фидбек ("✅" → успех, "⚠️ Ниже!" → команда)
            if "✅" in data.get("feedback", ""):
                play_sound("success")
            elif "Ниже!" in data.get("feedback", ""):
                play_sound("lower")

        cap.release()
        self.finished_signal.emit()

    def stop(self):
        self._run_flag = False
        self.wait()

    def get_analyzer(self):
        return self.analyzer

    def get_frames(self):
        return self.frames_buffer


class StartScreen(QWidget):
    """Экран ввода данных пользователя."""
    start_signal = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()

        title = QLabel("🏋️ Добро пожаловать в Отжимания-приседания!")
        title.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        # Поля ввода
        fields = [
            ("Логин:", "login"),
            ("Возраст:", "age"),
            ("Почта (для отчёта):", "email"),
            ("Папка для отчётов:", "folder"),
        ]

        self.inputs = {}
        for label_text, key in fields:
            row = QHBoxLayout()
            label = QLabel(label_text)
            if key == "folder":
                self.folder_line = QLineEdit()
                self.folder_btn = QPushButton("Выбрать...")
                self.folder_btn.clicked.connect(self.select_folder)
                row.addWidget(label)
                row.addWidget(self.folder_line)
                row.addWidget(self.folder_btn)
            else:
                edit = QLineEdit()
                if key == "age":
                    edit.setPlaceholderText("например, 25")
                elif key == "email":
                    edit.setPlaceholderText("user@example.com")
                row.addWidget(label)
                row.addWidget(edit)
                self.inputs[key] = edit
            layout.addLayout(row)

        # Пол
        gender_row = QHBoxLayout()
        gender_row.addWidget(QLabel("Пол:"))
        self.gender_combo = QComboBox()
        self.gender_combo.addItems(["Мужской", "Женский", "Другой"])
        gender_row.addWidget(self.gender_combo)
        layout.addLayout(gender_row)

        # Кнопка старта
        self.start_btn = QPushButton("Начать тренировку")
        self.start_btn.clicked.connect(self.on_start)
        layout.addWidget(self.start_btn)

        self.setLayout(layout)

    def select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку для отчётов")
        if folder:
            self.folder_line.setText(folder)

    def on_start(self):
        # Валидация
        login = self.inputs["login"].text().strip()
        age_text = self.inputs["age"].text().strip()
        email = self.inputs["email"].text().strip()
        folder = self.folder_line.text().strip()

        if not login:
            QMessageBox.warning(self, "Ошибка", "Введите логин!")
            return
        if not age_text.isdigit():
            QMessageBox.warning(self, "Ошибка", "Возраст должен быть числом!")
            return
        if not folder or not os.path.isdir(folder):
            QMessageBox.warning(self, "Ошибка", "Выберите корректную папку!")
            return

        user_data = {
            "login": login,
            "gender": self.gender_combo.currentText(),
            "age": int(age_text),
            "email": email,
            "output_folder": folder
        }
        self.start_signal.emit(user_data)


class ExerciseScreen(QWidget):
    """Экран выбора упражнения."""
    back_signal = pyqtSignal()
    exercise_selected_signal = pyqtSignal(str, dict)  # тип, user_data

    def __init__(self, user_data):
        super().__init__()
        self.user_data = user_data
        layout = QVBoxLayout()

        title = QLabel("Выберите упражнение")
        title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        self.pushup_btn = QPushButton("Отжимания")
        self.pushup_btn.clicked.connect(lambda: self.on_select("pushup"))
        self.squat_btn = QPushButton("Приседания")
        self.squat_btn.clicked.connect(lambda: self.on_select("squat"))

        layout.addWidget(self.pushup_btn)
        layout.addWidget(self.squat_btn)

        self.back_btn = QPushButton("← Назад")
        self.back_btn.clicked.connect(self.back_signal.emit)
        layout.addWidget(self.back_btn)

        self.setLayout(layout)

    def on_select(self, exercise_type):
        self.exercise_selected_signal.emit(exercise_type, self.user_data)


class TrainingScreen(QWidget):
    """Экран тренировки с видео."""
    finish_signal = pyqtSignal()
    back_to_exercise_signal = pyqtSignal(dict)

    def __init__(self, exercise_type, user_data):
        super().__init__()
        print(f"[DEBUG] TrainingScreen.__init__ начался для {exercise_type}")
        import traceback
        traceback.print_stack()
        self.exercise_type = exercise_type
        self.user_data = user_data
        self.frames_buffer = []
        self.analyzer = None

        layout = QVBoxLayout()

        # Заголовок
        title = QLabel(f"Тренировка: {'Отжимания' if exercise_type == 'pushup' else 'Приседания'}")
        title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        # Видео-виджет
        self.video_label = QLabel("Камера загружается...")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        layout.addWidget(self.video_label)

        # Счётчик повторений
        self.counter_label = QLabel("Повторы: 0")
        self.counter_label.setFont(QFont("Arial", 12))
        self.counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.counter_label)

        # Кнопки
        btn_layout = QHBoxLayout()
        self.finish_btn = QPushButton("✅ Завершить")
        self.finish_btn.clicked.connect(self.on_finish)
        self.restart_btn = QPushButton("🔄 Перезапустить")
        self.restart_btn.clicked.connect(self.restart_analysis)
        btn_layout.addWidget(self.restart_btn)
        btn_layout.addWidget(self.finish_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

        # Запуск потока
        self.thread = VideoThread(exercise_type)
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.update_data_signal.connect(self.update_data)
        self.thread.finished_signal.connect(self.on_thread_finished)
        self.thread.start()

    def restart_analysis(self):
        """Перезапуск анализа (сброс счётчика)."""
        if self.thread and self.thread.isRunning():
            self.thread.analyzer.reset()
            self.counter_label.setText("Повторы: 0")

    def update_image(self, qt_image):
        self.video_label.setPixmap(QPixmap.fromImage(qt_image))

    def update_data(self, data):
        self.counter_label.setText(f"Повторы: {data.get('counter', 0)}")

    def on_thread_finished(self):
        pass

    def on_finish(self):
        if self.thread:
            self.thread.stop()
            self.analyzer = self.thread.get_analyzer()
            self.frames_buffer = self.thread.get_frames()
            self.generate_report()
            self.finish_signal.emit()

    def generate_report(self):
        """Формирует отчёт после завершения."""
        if not self.analyzer or not self.frames_buffer:
            return

        folder = self.user_data["output_folder"]
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        exercise_name = "pushup" if self.exercise_type == "pushup" else "squat"

        # Имена файлов
        video_path = os.path.join(folder, f"{exercise_name}_{timestamp}.mp4")
        csv_path = os.path.join(folder, f"{exercise_name}_{timestamp}.csv")
        pdf_path = os.path.join(folder, f"{exercise_name}_{timestamp}.pdf")
        best_img_path = os.path.join(folder, f"{exercise_name}_{timestamp}_best.jpg")
        worst_img_path = os.path.join(folder, f"{exercise_name}_{timestamp}_worst.jpg")

        # 1. Видео
        save_video_with_overlay(video_path, self.frames_buffer)

        # 2. CSV
        save_csv_report(csv_path, self.analyzer.frame_data_log)

        # 3. Лучший/худший кадры
        best_idx, worst_idx = find_best_worst_frames(
            self.analyzer.frame_data_log, self.frames_buffer, self.exercise_type
        )
        if self.frames_buffer:
            save_frame_as_image(self.frames_buffer[best_idx], best_img_path)
            save_frame_as_image(self.frames_buffer[worst_idx], worst_img_path)

        # 4. PDF
        summary = self.analyzer.get_summary_stats()
        generate_pdf_report(pdf_path, summary, best_img_path, worst_img_path, self.user_data, self.analyzer.frame_data_log)

        QMessageBox.information(self, "✅ Готово!",
                                f"Отчёт сохранён в:\n{folder}\n\nВидео: {os.path.basename(video_path)}\nCSV: {os.path.basename(csv_path)}\nPDF: {os.path.basename(pdf_path)}")

    def closeEvent(self, event):
        if self.thread:
            self.thread.stop()
        event.accept()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Отжимания-приседания — Анализ упражнений")
        self.resize(800, 600)

        # 🧠 ВАЖНО: храним ссылки на ВСЕ экраны, чтобы Python их не удалил
        self.start_screen = None
        self.exercise_screen = None
        self.training_screen = None

        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)

        self.show_start_screen()

    def show_start_screen(self):
        if self.start_screen is None:
            self.start_screen = StartScreen()
            self.start_screen.start_signal.connect(self.on_user_data)
            self.stacked_widget.addWidget(self.start_screen)
        self.stacked_widget.setCurrentWidget(self.start_screen)

    def on_user_data(self, user_data):
        # Создаём экран выбора упражнения И сохраняем ссылку
        self.exercise_screen = ExerciseScreen(user_data)
        self.exercise_screen.back_signal.connect(self.show_start_screen)
        self.exercise_screen.exercise_selected_signal.connect(self.on_exercise_selected)
        self.stacked_widget.addWidget(self.exercise_screen)
        self.stacked_widget.setCurrentWidget(self.exercise_screen)

    def on_exercise_selected(self, exercise_type, user_data):
        # Создаём тренировочный экран И сохраняем ссылку
        self.training_screen = TrainingScreen(exercise_type, user_data)
        # Подключаем сигналы ДО добавления в stacked_widget
        self.training_screen.finish_signal.connect(self.show_start_screen)
        self.training_screen.back_to_exercise_signal.connect(lambda: self.on_user_data(user_data))
        self.stacked_widget.addWidget(self.training_screen)
        self.stacked_widget.setCurrentWidget(self.training_screen)

    def closeEvent(self, event):
        # Корректное завершение потока при закрытии окна
        if self.training_screen and self.training_screen.thread and self.training_screen.thread.isRunning():
            self.training_screen.thread.stop()
        event.accept()



if __name__ == "__main__":
    app = QApplication(sys.argv)

    # Проверка наличия звуков
    for sound in ["success", "lower"]:
        path = os.path.join("assets", "sounds", f"{sound}.wav")
        if not os.path.exists(path):
            print(f"⚠️ Внимание: {path} отсутствует. Звук не будет воспроизводиться.")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())