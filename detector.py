from pathlib import Path
from threading import Lock
import time
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
EXPECTED = {0:'focused',1:'using_phone',2:'drowsy',3:'smoking',4:'phone',5:'cigarette'}
STATUS = {'focused':('FOKUS',(40,180,80)), 'using_phone':('PERINGATAN: MAIN HP',(0,0,240)), 'drowsy':('PERINGATAN: MENGANTUK',(0,0,240)), 'smoking':('PERINGATAN: MEROKOK',(0,150,255))}

class Detector:
    def __init__(self):
        self.model = YOLO(str(ROOT/'models'/'best.pt'))
        if dict(self.model.names) != EXPECTED:
            raise ValueError(f'Label model tidak sesuai: {self.model.names}')
        self.lock = Lock()

    def detect(self, frame, conf=.25, imgsz=640, objects=True):
        start = time.perf_counter()
        with self.lock:
            result = self.model.predict(frame, conf=conf, imgsz=imgsz, device='cpu', verbose=False, classes=None if objects else [0,1,2,3])[0]
            boxes = [(EXPECTED[int(c)],float(p)) for c,p in zip(result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist())]
            annotated = result.plot()
        behavior = [(n,p) for n,p in boxes if n in STATUS]
        risks = [(n,p) for n,p in behavior if n != 'focused']
        chosen = max(risks or behavior, key=lambda x:x[1], default=None)
        label,color = STATUS[chosen[0]] if chosen else ('STATUS TIDAK DIKETAHUI',(180,180,180))
        if chosen: label += f' {chosen[1]:.0%}'
        fps = 1/max(time.perf_counter()-start,1e-6)
        cv2.rectangle(annotated,(0,0),(annotated.shape[1],65),(25,25,25),-1)
        scale = min(.65, annotated.shape[1]/700)
        cv2.putText(annotated,label,(8,25),cv2.FONT_HERSHEY_SIMPLEX,scale,color,2,cv2.LINE_AA)
        cv2.putText(annotated,f'Processing FPS: {fps:.1f}',(8,51),cv2.FONT_HERSHEY_SIMPLEX,scale,(240,240,240),1,cv2.LINE_AA)
        return annotated, boxes
