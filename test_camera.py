# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 09:31:13 2025

@author: 1
"""

import cv2

print("Проверка камеры...")
cap = cv2.VideoCapture(0)
print("cap.isOpened():", cap.isOpened())
if cap.isOpened():
    ret, frame = cap.read()
    print("ret:", ret)
    if ret:
        print("✅ Кадр получен. Форма:", frame.shape)
        cv2.imshow("Test", frame)
        cv2.waitKey(2000)
    cap.release()
cv2.destroyAllWindows()