import cv2

from instancerig.BodyPixDetector import BodyPixDetector

image = cv2.imread("media/human.jpg")

detector = BodyPixDetector()
result = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

h, w = image.shape[:2]
for kp in result:
    x, y = round(w * kp.x), round(h * kp.y)
    cv2.drawMarker(image, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 15, 1)

cv2.imshow("BodyPix Test", image)
cv2.waitKey()
