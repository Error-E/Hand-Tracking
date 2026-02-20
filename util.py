import cv2
import numpy as np
def draw_rectangle(image, points, targets):
    for box in targets:
        x1, y1 = box[0]
        x2, y2 = box[1]
        x_min, x_max = sorted([x1,x2])
        y_min, y_max = sorted([y1,y2])
        detected = False

        if points:
            for hand in points:
                hand = np.array(hand)
                inside_x = (hand[:, 0] >= x_min) & (hand[:, 0] <= x_max)
                inside_y = (hand[:, 1] >= y_min) & (hand[:, 1] <= y_max)
                
                if np.any(inside_x & inside_y):
                    detected = True
                    break

        color = (0, 255, 0) if detected else (0, 0, 255)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)

    return image

