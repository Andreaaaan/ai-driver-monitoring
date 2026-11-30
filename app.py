import av
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
from detector import Detector, ROOT

st.set_page_config(page_title='AI Driver Monitoring', page_icon='🚘', layout='wide')
st.title('AI Driver Monitoring System')
st.caption('YOLOv8s · Live object detection · Webcam laptop / kamera HP')

@st.cache_resource
def load_detector():
    return Detector()

with st.sidebar:
    st.header('Pengaturan kamera')
    conf = st.slider('Confidence minimum', .10,.90,.25,.05)
    size = st.selectbox('Resolusi inferensi', [320,480,640],index=2)
    camera = st.radio('Kamera HP', ['Depan / webcam','Belakang'])
    objects = st.checkbox('Tampilkan objek HP dan rokok',True)
    st.caption('Ubah pengaturan saat stream berhenti, lalu tekan START kembali.')
    st.info('CPU server memproses frame. Resolusi lebih rendah dapat mempercepat deteksi.')

live, performance = st.tabs(['Live detection','Model performance'])
with live:
    st.write('Aktifkan kamera, izinkan akses browser, lalu peragakan perilaku dalam kondisi diam.')
    try:
        detector = load_detector()
    except Exception as exc:
        st.error(f'Model gagal dimuat: {exc}')
        st.stop()
    facing = 'user' if camera == 'Depan / webcam' else 'environment'
    def process(frame):
        image = frame.to_ndarray(format='bgr24')
        output, _ = detector.detect(image, conf, size, objects)
        return av.VideoFrame.from_ndarray(output, format='bgr24')
    ice = [{'urls':['stun:stun.l.google.com:19302']}]
    try:
        turn = st.secrets.get('turn')
    except st.errors.StreamlitSecretNotFoundError:
        turn = None
    if turn:
        ice.append(dict(turn))
    webrtc_streamer(key=f'driver-{facing}-{conf}-{size}-{objects}',mode=WebRtcMode.SENDRECV,
        rtc_configuration={'iceServers':ice},
        media_stream_constraints={'video':{'facingMode':{'ideal':facing},'width':{'ideal':640},'height':{'ideal':480},'frameRate':{'ideal':15,'max':30}},'audio':False},
        video_frame_callback=process,async_processing=True)
    st.markdown('🟢 **Focused** · 🔴 **Using phone / Drowsy** · 🟠 **Smoking** · ⚪ **Unknown**')
    st.caption('Frame diproses pada mesin yang menjalankan aplikasi; tidak disimpan oleh kode ini. FPS adalah laju pemrosesan, bukan FPS kamera. Model tidak memastikan keselamatan pengendara.')
with performance:
    st.subheader('Hasil training asli')
    st.caption('Grafik dari hasil training yang disertakan, bukan evaluasi live.')
    for f in ['results.png','confusion_matrix.png','BoxF1_curve.png']:
        st.image(str(ROOT/'assets'/f),caption=f)
