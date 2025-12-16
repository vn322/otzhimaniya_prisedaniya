# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 07:58:46 2025

@author: AlErm
"""

# utils.py — вспомогательные функции: расчёт углов, энтропии, звука

import math
import numpy as np
from scipy.stats import entropy
import pygame
import os

# Инициализация pygame для звука (делаем один раз)
pygame.mixer.init()

def calculate_angle(a, b, c):
    """
    Рассчитывает угол между тремя точками (в градусах).
    a, b, c — кортежи (x, y) координат ключевых точек.
    b — вершина угла (локоть/колено).
    """
    # Вектор BA
    ba = np.array([a[0] - b[0], a[1] - b[1]])
    # Вектор BC
    bc = np.array([c[0] - b[0], c[1] - b[1]])

    # Скалярное произведение
    dot = np.dot(ba, bc)
    # Длины векторов
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    # Защита от деления на ноль
    if norm_ba == 0 or norm_bc == 0:
        return 0.0

    # Косинус угла
    cos_angle = dot / (norm_ba * norm_bc)
    # Ограничиваем cos_angle в [-1, 1] из-за возможных ошибок округления
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    # Угол в радианах → в градусы
    angle_rad = math.acos(cos_angle)
    angle_deg = math.degrees(angle_rad)

    return angle_deg


def calculate_angular_velocity(prev_angle, curr_angle, time_delta_sec):
    """
    Рассчитывает угловую скорость: Δугол / Δt (градусы/сек).
    Если time_delta слишком мал — возвращаем 0 (стабильность).
    """
    if time_delta_sec <= 0.001:
        return 0.0
    return abs(curr_angle - prev_angle) / time_delta_sec


def calculate_shannon_entropy(angles_list):
    """
    Рассчитывает энтропию по Шеннону для списка углов.
    Преобразует углы в "распределение вероятностей":
    - разбиваем на бины (например, по 5 градусов),
    - считаем частоту,
    - вычисляем энтропию.
    """
    if len(angles_list) == 0:
        return 0.0

    # Нормализуем углы в диапазон [0, 180]
    filtered = [a for a in angles_list if 0 <= a <= 180]
    if len(filtered) == 0:
        return 0.0

    # Создаём гистограмму (10 бинов)
    hist, _ = np.histogram(filtered, bins=10, range=(0, 180))
    # Преобразуем в вероятности
    probs = hist / np.sum(hist)
    # Убираем нулевые вероятности (log(0) = -inf)
    probs = probs[probs > 0]
    # Считаем энтропию
    return entropy(probs, base=2)


def play_sound(sound_name):
    """
    Проигрывает звуковой файл из assets/sounds/.
    sound_name: "success" или "lower"
    """
    try:
        sound_path = os.path.join("assets", "sounds", f"{sound_name}.wav")
        if not os.path.exists(sound_path):
            print(f"⚠️ Файл {sound_path} не найден!")
            return
        sound = pygame.mixer.Sound(sound_path)
        sound.play()
    except Exception as e:
        print(f"❌ Ошибка воспроизведения звука: {e}")