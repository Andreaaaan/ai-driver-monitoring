import base64
import time
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from detector import Detector, ROOT

st.set_page_config(page_title='AI Driver Monitoring', page_icon='🚘', layout='wide')
st.title('AI Driver Monitoring System')
st.caption('YOLOv8s · Browser camera · Tanpa STUN/TURN')
camera = components.declare_component('driver_camera', path=str(ROOT / 'camera_component'))

@st.cache_resource
def load_detector():
    return Detector()

with st.sidebar:
    st.header('Pengaturan')
    conf = st.slider('Confidence minimum', .10, .90, .25, .05)
    size = st.selectbox('Resolusi inferensi', [320,480,640])
    rate = st.slider('Target frame per detik', 1, 8, 3)
    facing = 'environment' if st.radio('Kamera', ['Depan / webcam','Belakang']) == 'Belakang' else 'user'
    objects = st.checkbox('Tampilkan objek HP dan rokok', True)
    page = st.radio('Halaman', ['Live detection','Model performance'])
    st.caption('Target FPS bukan jaminan. Ubah kamera dengan STOP lalu START.')

if page == 'Model performance':
    for f in ['results.png','confusion_matrix.png','BoxF1_curve.png']:
        st.image(str(ROOT/'assets'/f),caption=f)
    st.stop()

st.caption('Video asli tampil langsung; hasil deteksi diperbarui setiap frame yang selesai diproses. Lakukan demo saat tidak berkendara.')
if 'camera_result' not in st.session_state:
    st.session_state.camera_result = {}
packet = camera(result=st.session_state.camera_result, facing=facing, rate=rate, key='live_camera', default=None)
if isinstance(packet, dict) and isinstance(packet.get('id'), str) and packet['id'] != st.session_state.camera_result.get('id'):
    response = {'id': packet['id']}
    try:
        encoded = packet.get('jpeg','')
        if not isinstance(encoded,str) or len(encoded)>800000:
            raise ValueError('Frame terlalu besar atau tidak valid')
        raw = base64.b64decode(encoded, validate=True)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or max(image.shape[:2]) > 1280:
            raise ValueError('Gambar tidak valid')
        start = time.perf_counter()
        output, boxes = load_detector().detect(image, conf, size, objects)
        ok, jpeg = cv2.imencode('.jpg', output, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if not ok:
            raise RuntimeError('Encoding gagal')
        response.update(jpeg=base64.b64encode(jpeg).decode('ascii'), boxes=boxes, ms=round((time.perf_counter()-start)*1000))
    except Exception as exc:
        response['error'] = str(exc)
    st.session_state.camera_result = response
    st.rerun()
st.caption('Frame dikirim ke server melalui koneksi aplikasi dan tidak ditulis ke disk oleh kode ini. Bukan sistem keselamatan tersertifikasi.')
