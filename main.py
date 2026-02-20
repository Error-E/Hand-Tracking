import cv2
from model import run
from util import draw_rectangle
import numpy as np
cap = cv2.VideoCapture(1)
a = 15
b = 100
c = 15 
d = 600
box_location = np.array([[(a,a),(b,b)],[(d-b,b),(d,c)]])

while True : 
    success, img = cap.read()
    hand, img = run(img)
    print(hand)
    img = draw_rectangle(image= img, points= hand, targets = box_location)
    img = cv2.flip(img, 1)
    cv2.imshow("Image",img)
    cv2.waitKey(1)

