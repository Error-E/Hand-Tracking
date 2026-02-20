import socket
import cv2
from model import getXYZ
cap = cv2.VideoCapture(1)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
serverAddressPort = ("127.0.0.1", 5052)
success, img = cap.read()
h, w = img.shape[:2]
neww, newh = int(w * 0.4), int(h * 0.4)
while True : 
    success, img = cap.read()
    data = getXYZ(img)
    sock.sendto(str.encode(str(data)), serverAddressPort)
    #img = cv2.flip(img, 1)
    img = cv2.resize(img, (neww, newh))
    cv2.imshow("Image",img)
    cv2.resizeWindow('Image', 50,50)
    cv2.waitKey(1)



