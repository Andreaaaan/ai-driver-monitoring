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


@st.cache_resource
def load_detector():
    return Detector()

with st.sidebar:
    st.header('Navigasi')
    page = st.selectbox('Pilih halaman', ['Live detection', 'Upload foto', 'Model comparison'])
    st.header('Pengaturan')
    conf = st.slider('Confidence minimum', .10, .90, .25, .05)
    size = st.selectbox('Resolusi inferensi', [320,480,640], index=2 if page == 'Upload foto' else 0, key='size_'+page)
    objects = st.checkbox('Tampilkan objek HP dan rokok', True)
    if page == 'Live detection':
        rate = st.slider('Target frame per detik', 1, 8, 3)
        facing = 'environment' if st.radio('Kamera', ['Depan / webcam','Belakang']) == 'Belakang' else 'user'
        st.caption('Target FPS bukan jaminan. Ubah kamera dengan STOP lalu START.')

if page != 'Live detection':
    st.session_state.pop('camera_result', None)

if page == 'Upload foto':
    from PIL import Image, ImageOps
    import io
    import hashlib
    st.subheader('Upload Foto Pengendara')
    st.caption('Unggah foto untuk mendeteksi perilaku pengendara menggunakan model YOLOv8s yang sama.')
    uploaded = st.file_uploader('Pilih foto', type=['jpg','jpeg','png','webp'])
    if uploaded is None:
        st.session_state.pop('photo_result', None)
        st.info('Silakan pilih foto untuk memulai deteksi.')
        st.stop()
    data = uploaded.getvalue()
    try:
        if len(data) > 10 * 1024 * 1024:
            raise ValueError('Ukuran foto maksimal 10 MB.')
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > 25_000_000:
                raise ValueError('Resolusi foto terlalu besar (maksimal 25 megapiksel).')
            photo = ImageOps.exif_transpose(source).convert('RGB')
        photo.thumbnail((1600,1600))
        frame = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)
    except Exception:
        st.error('Foto tidak valid atau melebihi batas 10 MB / 25 megapiksel.')
        st.stop()
    signature = (hashlib.sha256(data).hexdigest(), conf, size, objects)
    left, right = st.columns(2)
    with left:
        st.image(photo, caption='Foto asli', use_container_width=True)
    if st.button('Mulai deteksi', type='primary'):
        st.session_state.pop('photo_result', None)
        try:
            with st.spinner('Memproses foto...'):
                start = time.perf_counter()
                output, boxes = load_detector().detect(frame, conf, size, objects)
                elapsed = time.perf_counter() - start
                st.session_state.photo_result = (signature, output, boxes, elapsed)
        except Exception as exc:
            st.error('Inferensi gagal. Periksa log aplikasi.')
            print(repr(exc))
    saved = st.session_state.get('photo_result')
    if saved and saved[0] == signature:
        _, output, boxes, elapsed = saved
        with right:
            st.image(output, channels='BGR', caption='Hasil deteksi YOLOv8s', use_container_width=True)
        labels = {'focused':'Fokus','using_phone':'Menggunakan HP','drowsy':'Mengantuk','smoking':'Merokok','phone':'Objek HP','cigarette':'Objek rokok'}
        behavior = [(n,p) for n,p in boxes if n in ('focused','using_phone','drowsy','smoking')]
        risks = [(n,p) for n,p in behavior if n != 'focused']
        chosen = max(risks or behavior, key=lambda x:x[1], default=None)
        if chosen:
            message = f'Status: {labels[chosen[0]]} — {chosen[1]:.1%}'
            (st.success if chosen[0]=='focused' else st.warning)(message)
        else:
            st.info('Status pengendara tidak diketahui.')
        st.metric('Jumlah deteksi', len(boxes))
        st.caption(f'Waktu pemrosesan: {elapsed:.2f} detik')
        if boxes:
            st.table([{'Kategori':labels.get(n,n),'Confidence':f'{p:.1%}'} for n,p in boxes])
        ok, encoded = cv2.imencode('.jpg', output)
        if ok:
            st.download_button('Unduh hasil deteksi', encoded.tobytes(), 'hasil_deteksi.jpg', 'image/jpeg')
    else:
        with right:
            st.info('Klik Mulai deteksi untuk melihat hasil.')
    st.caption('Untuk demonstrasi, bukan sistem keselamatan tersertifikasi.')
    st.stop()

if page == 'Model comparison':
    import pandas as pd
    st.header('Perbandingan YOLOv8s dan Faster R-CNN')
    st.caption('Metrik berasal dari riwayat validasi training, bukan pengujian ulang checkpoint pada test set yang sama.')
    y = pd.read_csv(ROOT/'assets'/'results.csv')
    r = pd.read_csv(ROOT/'assets'/'fasterrcnn_history.csv')
    metrics = [('mAP50','metrics/mAP50(B)','val_mAP50'),('mAP50–95','metrics/mAP50-95(B)','val_mAP50-95')]
    rows = []
    for name, a, b in metrics:
        rows.append({'Metrik':name+' akhir','YOLOv8s':y[a].iloc[-1]*100,'Faster R-CNN':r[b].iloc[-1]*100})
        rows.append({'Metrik':name+' tertinggi','YOLOv8s':y[a].max()*100,'Faster R-CNN':r[b].max()*100})
    summary = pd.DataFrame(rows).set_index('Metrik')
    st.dataframe(summary.style.format('{:.2f}%'), use_container_width=True)
    st.bar_chart(summary)
    for name,a,b in metrics:
        st.subheader(name+' per epoch')
        series = pd.concat([y.set_index('epoch')[a].rename('YOLOv8s'),r.set_index('epoch')[b].rename('Faster R-CNN')],axis=1)*100
        st.line_chart(series)
    st.table(pd.DataFrame({'Model':['YOLOv8s','Faster R-CNN'],'Epoch tercatat':[int(y.epoch.iloc[-1]),int(r.epoch.iloc[-1])],'Checkpoint':['last.pt','fasterrcnn_best.pth'],'Ukuran (MB)':[22.50,165.83]}))
    st.info('YOLOv8s last.pt digunakan untuk live detection dan upload foto. Faster R-CNN ditampilkan sebagai pembanding riwayat validasi; belum digunakan untuk inferensi aplikasi karena mapping kelas belum tersedia.')
    st.warning('Grafik evaluasi YOLO berikut berasal dari output training; confusion matrix dan F1 curve mungkin menggambarkan best.pt, bukan last.pt. Perbandingan final memerlukan test set dan protokol evaluasi yang sama.')
    for f in ['results.png','confusion_matrix.png','BoxF1_curve.png']:
        st.image(str(ROOT/'assets'/f),caption=f)
    st.stop()

camera = components.declare_component('driver_camera', path=str(ROOT / 'camera_component'))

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
