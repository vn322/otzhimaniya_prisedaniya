# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 07:56:09 2025

@author: AlErm
report_generator.py
"""

# report_generator.py — генерация CSV и PDF отчётов




import os
import pandas as pd
import cv2
import numpy as np

# === ИМПОРТЫ REPORTLAB (до matplotlib!) ===
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer,
    Image as RLImage  # ← короткое имя, но уникальное
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# === РЕГИСТРАЦИЯ ШРИФТА ===
def _register_font():
    try:
        font_path = os.path.join("assets", "fonts", "DejaVuSans.ttf")
        if not os.path.exists(font_path):
            import sys
            if hasattr(sys, '_MEIPASS'):
                font_path = os.path.join(sys._MEIPASS, "assets", "fonts", "DejaVuSans.ttf")
        pdfmetrics.registerFont(TTFont('DejaVu', font_path))
        print("✅ Шрифт DejaVu зарегистрирован для PDF.")
        return True
    except Exception as e:
        print(f"⚠️ Не удалось зарегистрировать шрифт DejaVu: {e}")
        return False

FONT_OK = _register_font()

# === ФУНКЦИИ БЕЗ MATPLOTLIB (основной поток) ===

def save_video_with_overlay(video_path, frames_list, fps=30):
    if not frames_list:
        print("⚠️ Нет кадров для сохранения видео.")
        return
    h, w, _ = frames_list[0].shape
    out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for frame in frames_list:
        out.write(frame)
    out.release()
    print(f"✅ Видео сохранено: {video_path}")

def save_csv_report(csv_path, frame_data_log):
    if not frame_data_log:
        print("⚠️ Нет данных для CSV.")
        return
    pd.DataFrame(frame_data_log).to_csv(csv_path, index=False, float_format="%.3f")
    print(f"✅ CSV сохранён: {csv_path}")

def save_frame_as_image(frame, path):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, frame)
        print(f"🖼️ Кадр сохранён: {path}")
    except Exception as e:
        print(f"❌ Ошибка сохранения кадра {path}: {e}")

def find_best_worst_frames(frame_data_log, frames_list, exercise_type="pushup"):
    if not frame_data_log or len(frames_list) == 0:
        return 0, 0
    entropy_vals = [d.get("shannon_entropy", 0) for d in frame_data_log]
    return int(np.argmin(entropy_vals)), int(np.argmax(entropy_vals))

# === ГЕНЕРАЦИЯ PDF — с графиками БЕЗ коллизий ===
def generate_pdf_report(pdf_path, summary, best_frame_path=None, worst_frame_path=None, user_info=None, frame_data_log=None):
    try:
        # Создаём временный каталог для графиков
        temp_dir = os.path.join(os.path.dirname(pdf_path), "temp_graphs")
        os.makedirs(temp_dir, exist_ok=True)

        doc = SimpleDocTemplate(pdf_path, pagesize=A4)
        styles = getSampleStyleSheet()

        if FONT_OK:
            styles['Normal'].fontName = 'DejaVu'
            styles['Title'].fontName = 'DejaVu'
            styles['Heading2'].fontName = 'DejaVu'

        # === Стили ===
        story = []
        title = Paragraph("Отчёт по выполнению упражнения", styles['Title'])
        story.append(title)
        story.append(Spacer(1, 12))

        if user_info:
            user_text = (
                f"Пользователь: {user_info.get('login', '—')} | "
                f"Пол: {user_info.get('gender', '—')} | "
                f"Возраст: {user_info.get('age', '—')}"
            )
            story.append(Paragraph(user_text, styles['Normal']))
            story.append(Spacer(1, 12))

        # Основные показатели
        total_time = summary.get("frame_count", 0) / 30.0
        avg_reps_per_min = summary.get("total_reps", 0) / (total_time / 60) if total_time > 0 else 0
        info_text = (
            f"Общее время выполнения: {total_time:.1f} сек\n"
            f"Средняя скорость: {avg_reps_per_min:.1f} повторов/мин\n"
            f"Всего повторений: {summary.get('total_reps', 0)}\n"
            f"Кадров обработано: {summary.get('frame_count', 0)}"
        )
        story.append(Paragraph(info_text, styles['Normal']))
        story.append(Spacer(1, 12))

        # Сводка
        df = pd.DataFrame(frame_data_log)
        data = [
            ["Показатель", "Значение"],
            ["Повторы", str(summary.get("total_reps", 0))],
            ["Время (сек)", f"{total_time:.1f}"],
            ["Скорость (повт/мин)", f"{avg_reps_per_min:.1f}"],
        ]

        # Углы и статистика
        for joint, col in [("Локоть L", "elbow_left_angle"), ("Локоть R", "elbow_right_angle"),
                           ("Колено L", "knee_left_angle"), ("Колено R", "knee_right_angle")]:
            if col in df.columns:
                s = df[col].dropna()
                if not s.empty:
                    data.append([f"Сред. угол ({joint})", f"{s.mean():.1f}°"])

        if "shannon_entropy" in df.columns:
            s = df["shannon_entropy"].dropna()
            if not s.empty:
                data.append(["Сред. энтропия", f"{s.mean():.2f}"])

        table = Table(data, colWidths=[200, 150])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'DejaVu' if FONT_OK else 'Helvetica-Bold'),
            ('FONTNAME', (0, 1), (-1, -1), 'DejaVu' if FONT_OK else 'Helvetica'),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))
        story.append(table)
        story.append(Spacer(1, 24))

        # === ГРАФИКИ — изолированный импорт ===
        try:
            import matplotlib
            matplotlib.use('Agg')  # ← важно: без GUI backend
            import matplotlib.pyplot as plt

            timestamps = [d.get("timestamp", 0) for d in frame_data_log]
            time_sec = [t - timestamps[0] for t in timestamps] if timestamps else []

            # График углов
            angles = []
            for name, col in [("Локоть Л", "elbow_left_angle"), ("Локоть П", "elbow_right_angle"),
                              ("Колено Л", "knee_left_angle"), ("Колено П", "knee_right_angle")]:
                if col in df.columns:
                    s = df[col].dropna()
                    if not s.empty:
                        angles.append((name, s.values))

            if angles:
                plt.figure(figsize=(8, 4))
                for label, values in angles:
                    plt.plot(time_sec[:len(values)], values, label=label)
                plt.title("Углы суставов")
                plt.xlabel("Время, сек")
                plt.ylabel("Угол, °")
                plt.legend()
                plt.grid(True)
                graph_path = os.path.join(temp_dir, "angles.png")
                plt.savefig(graph_path, dpi=120, bbox_inches='tight')
                plt.close()
                story.append(Paragraph("График углов:", styles['Heading2']))
                story.append(RLImage(graph_path, width=450, height=250))
                story.append(Spacer(1, 12))

            # График энтропии
            if "shannon_entropy" in df.columns:
                entropy_vals = df["shannon_entropy"].dropna()
                if not entropy_vals.empty:
                    plt.figure(figsize=(8, 3))
                    plt.plot(time_sec[:len(entropy_vals)], entropy_vals, color='purple')
                    plt.title("Энтропия")
                    plt.xlabel("Время, сек")
                    plt.ylabel("Биты")
                    plt.grid(True)
                    graph_path = os.path.join(temp_dir, "entropy.png")
                    plt.savefig(graph_path, dpi=120, bbox_inches='tight')
                    plt.close()
                    story.append(Paragraph("График энтропии:", styles['Heading2']))
                    story.append(RLImage(graph_path, width=450, height=200))
                    story.append(Spacer(1, 12))

        except Exception as e:
            print(f"⚠️ Графики не построены: {e}")

        # === Худший кадр ===
        if worst_frame_path and os.path.exists(worst_frame_path):
            story.append(Paragraph("Требует улучшения:", styles['Heading2']))
            story.append(RLImage(worst_frame_path, width=400, height=300))

        # Сборка
        doc.build(story)

        # Удаляем временные графики (опционально)
        import shutil
        try:
            shutil.rmtree(temp_dir)
        except:
            pass

        print(f"✅ PDF отчёт создан: {pdf_path}")

    except Exception as e:
        print(f"❌ Ошибка генерации PDF: {e}")
        import traceback
        traceback.print_exc()