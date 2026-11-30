import numpy as np
from detector import Detector
model = Detector()
print('Class mapping:',model.model.names)
frame = np.zeros((480,640,3),dtype=np.uint8)
output,boxes = model.detect(frame)
assert output.shape == frame.shape
print('CPU inference OK. Detections on synthetic blank image:',boxes)
