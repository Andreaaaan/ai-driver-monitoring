'use strict';
const $ = id => document.getElementById(id);
const video=$('video'), canvas=$('canvas'), status=$('status'), result=$('result');
let args={}, media=null, running=false, starting=false, pending=null, timer=null, watchdog=null, generation=0, lastSent=0;
function send(type, data={}) { window.parent.postMessage({isStreamlitMessage:true,type,...data}, window.location.origin); }
function height(){send('streamlit:setFrameHeight',{height:document.body.scrollHeight+8});}
function schedule(){clearTimeout(timer);if(running&&!pending)timer=setTimeout(capture,Math.max(0,1000/Math.max(1,args.rate||3)-(performance.now()-lastSent)));}
function stop(message='Kamera dihentikan'){
  generation++;running=false;starting=false;pending=null;clearTimeout(timer);clearTimeout(watchdog);
  if(media)media.getTracks().forEach(t=>t.stop());media=null;video.srcObject=null;
  result.removeAttribute('src');$('stats').textContent='';$('start').disabled=false;$('stop').disabled=true;status.textContent=message;height();
}
async function start(){
  if(running||starting)return;
  const token=++generation;starting=true;$('start').disabled=true;$('stop').disabled=false;
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('Kamera memerlukan HTTPS atau localhost.');
    status.textContent='Meminta izin kamera...';
    const stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:args.facing||'user'},width:{ideal:640},height:{ideal:480},frameRate:{ideal:15,max:24}}});
    if(token!==generation){stream.getTracks().forEach(t=>t.stop());return;}
    media=stream;video.srcObject=stream;await video.play();if(token!==generation)return;
    starting=false;running=true;status.textContent='Kamera aktif';lastSent=0;schedule();
  }catch(e){if(token===generation)stop('Kamera gagal: '+e.message);}
}
function capture(){
  if(!running||pending)return;
  if(!video.videoWidth){timer=setTimeout(capture,200);return;}
  const scale=Math.min(1,640/Math.max(video.videoWidth,video.videoHeight));canvas.width=Math.round(video.videoWidth*scale);canvas.height=Math.round(video.videoHeight*scale);
  canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
  const id=Date.now()+'-'+Math.random().toString(36).slice(2);pending=id;lastSent=performance.now();
  send('streamlit:setComponentValue',{value:{id,jpeg:canvas.toDataURL('image/jpeg',0.65).split(',')[1]},dataType:'json'});
  status.textContent='Memproses frame...';watchdog=setTimeout(()=>stop('Server tidak merespons. Tekan START untuk mencoba lagi.'),90000);
}
window.addEventListener('message',event=>{
  if(event.source!==window.parent||event.origin!==window.location.origin||event.data?.type!=='streamlit:render')return;
  args=event.data.args||{};const r=args.result||{};
  if(running&&pending&&r.id===pending){
    clearTimeout(watchdog);pending=null;
    if(r.error){stop('Inferensi gagal: '+r.error);return;}
    if(r.jpeg)result.src='data:image/jpeg;base64,'+r.jpeg;
    const elapsed=performance.now()-lastSent;
    $('stats').textContent=`End-to-end: ${(1000/Math.max(elapsed,1000/(args.rate||3))).toFixed(1)} FPS (estimasi) · Server: ${r.ms} ms · `+(r.boxes||[]).map(b=>`${b[0]} ${(b[1]*100).toFixed(0)}%`).join(' · ');
    status.textContent='Deteksi aktif';schedule();
  }
  height();
});
$('start').onclick=start;$('stop').onclick=()=>stop();window.addEventListener('pagehide',()=>stop());
new ResizeObserver(height).observe(document.body);
send('streamlit:componentReady',{apiVersion:1});height();
