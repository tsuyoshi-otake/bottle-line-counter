'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const video = $('video');
  const canvas = $('overlay');
  const ctx = canvas.getContext('2d');
  const chart = $('throughputChart');
  const chartCtx = chart.getContext('2d');
  const state = {videos: [], source: null, result: null, job: null, frames: [], events: [], busy: false,
    edit: null, drag: null, config: null, defaults: null, modes: [], dirty: false, lastTableKey: '', toastTimer: null};
  const controls = ['detectorMode','threshold','lineAx','lineAy','lineBx','lineBy','direction','hysteresis','maxLost','minHits','matchDistance'];
  const finite = (v, fallback = null) => Number.isFinite(Number(v)) && v !== null && v !== undefined ? Number(v) : fallback;
  const number = (v, digits = 0) => v === null || v === undefined || !Number.isFinite(+v) ? '—' : (+v).toLocaleString('ja-JP', {maximumFractionDigits: digits, minimumFractionDigits: digits});
  const time = s => {s = Math.max(0, finite(s, 0)); return `${Math.floor(s / 60).toString().padStart(2,'0')}:${Math.floor(s % 60).toString().padStart(2,'0')}`;};
  const stamp = s => `${time(s)}.${Math.floor((finite(s,0) % 1) * 1000).toString().padStart(3,'0')}`;
  const clamp = v => Math.max(0, Math.min(1, v));

  function toast(message) {
    $('toast').textContent = message; $('toast').hidden = false;
    clearTimeout(state.toastTimer); state.toastTimer = setTimeout(() => $('toast').hidden = true, 10000);
  }
  async function api(path, options) {
    const response = await fetch(path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {const payload = await response.json(); detail = typeof payload.detail === 'string' ? payload.detail : JSON.stringify(payload.detail);} catch (_) {}
      throw new Error(detail);
    }
    return response.json();
  }
  function setStatus(text, kind = '') { $('runStatus').textContent = text; $('runStatus').className = `run-state ${kind}`; }
  function updateAvailability() {
    const selected = state.modes.find(m => m.id === $('detectorMode').value);
    const missing = selected?.available === false;
    $('setupHint').hidden = Boolean(state.source) && !missing;
    $('analyzeButton').disabled = state.busy || !state.source || missing;
  }
  function setBusy(busy) {
    state.busy = busy; $('analysisOverlay').hidden = !busy;
    updateAvailability();
    $('analyzeButton').innerHTML = busy ? '解析中…' : '<span>▶</span> 解析を開始';
    for (const id of [...controls,'sampleSelect','fileInput','editLine','editRoi','clearRoi']) $(id).disabled = busy;
    if (busy) setEdit(null);
  }
  function getConfig() {
    const base = state.config || {};
    const mode = $('detectorMode').value;
    const saved = modelThreshold(base, mode);
    const displayed = Number($('threshold').value);
    // Keep the exact serialized float when the slider still shows its rounded value.
    const high = saved !== null && Number(saved.toFixed(2)) === displayed ? saved : displayed;
    return {...base, detector_mode: mode, roi: base.roi || [0,0,1,1],
      line: {...base.line, a: [+ $('lineAx').value,+ $('lineAy').value], b: [+ $('lineBx').value,+ $('lineBy').value],
        direction: + $('direction').value, hysteresis: + $('hysteresis').value},
      detection_threshold: high,
      tracking: {...base.tracking, high_threshold: high, max_lost_s: + $('maxLost').value, min_hits: + $('minHits').value, max_center_distance: + $('matchDistance').value}};
  }
  function modelThreshold(config, mode) {
    const value = config?.model_thresholds?.[mode];
    return typeof value === 'number' && Number.isFinite(value) && value >= 0.01 && value <= 1 ? value : null;
  }
  function applyConfig(config) {
    state.config = structuredClone(config);
    if (config.detector_mode && [...$('detectorMode').options].some(o=>o.value===config.detector_mode)) $('detectorMode').value=config.detector_mode;
    const line = config.line || {a:[0.5,0.12],b:[0.5,0.9],direction:-1,hysteresis:0.012};
    $('lineAx').value = line.a[0]; $('lineAy').value = line.a[1]; $('lineBx').value = line.b[0]; $('lineBy').value = line.b[1];
    $('direction').value = line.direction; $('hysteresis').value = line.hysteresis;
    $('threshold').value = modelThreshold(config, $('detectorMode').value) ?? config.detection_threshold ?? 0.35;
    $('thresholdValue').value = Number($('threshold').value).toFixed(2);
    $('maxLost').value = config.tracking?.max_lost_s ?? 0.8; $('minHits').value = config.tracking?.min_hits ?? 2;
    $('matchDistance').value = config.tracking?.max_center_distance ?? 60;
    roiSummary();
  }
  function roiSummary() {const r = state.config?.roi || [0,0,1,1]; $('roiSummary').textContent = `ROI: x ${r[0].toFixed(2)} / y ${r[1].toFixed(2)} / w ${r[2].toFixed(2)} / h ${r[3].toFixed(2)}`;}
  function dirty() {
    state.dirty = true; $('dirtyNotice').hidden = !state.result;
    $('thresholdValue').value = Number($('threshold').value).toFixed(2);
  }
  function clearResults() {
    state.result = null; state.frames = []; state.events = []; state.job = null; state.lastTableKey = ''; state.dirty = false;
    $('dirtyNotice').hidden = true;
    document.querySelectorAll('[data-export]').forEach(b => b.disabled = true);
    $('modelName').textContent = 'MODEL: 未実行'; $('chartEmpty').hidden = false;
    $('inferenceFps').textContent = '—'; $('latency').textContent = '—';
    setStatus('STANDBY'); updateStats(null);
  }
  function chooseSource(source) {
    if (!source) return;
    video.pause(); setEdit(null); clearResults(); state.source = source;
    applyConfig(source.recommended_config || state.defaults);
    updateAvailability();
    $('creditLine').textContent = source.recommended_config?.source_credit || 'この素材のクレジットは未登録です';
    video.src = source.url; video.load();
    $('videoName').textContent = source.display_name || source.name;
    $('sourceSummary').textContent = `${source.width} × ${source.height} · ${number(source.fps,1)} FPS · ${time(source.duration)}`;
    $('sourceResolution').textContent = `${source.width} × ${source.height}`;
    $('videoFps').textContent = number(source.fps,1);
    $('emptyState').hidden = true;
    $('videoStage').style.aspectRatio = `${source.width} / ${source.height}`;
  }
  function addSource(source, select = true) {
    if (!state.videos.find(s => s.id === source.id)) {
      state.videos.push(source);
      const option = document.createElement('option'); option.value = source.id; option.textContent = source.display_name || source.name;
      $('sampleSelect').querySelector('option[value=""]')?.remove();
      $('sampleSelect').append(option);
    }
    if (select) {$('sampleSelect').value = source.id; chooseSource(source);}
  }
  async function upload(file) {
    if (!file || state.busy) return;
    if (file.size > 512 * 1024 * 1024) {toast('512 MiB以下の動画を選んでください。');return;}
    const form = new FormData(); form.append('file', file);
    $('sourceSummary').textContent = '動画をアップロードしています…'; $('analyzeButton').disabled = true;
    try {const source = await api('/api/upload', {method:'POST', body:form}); addSource(source);}
    catch (error) {toast(`アップロードできませんでした: ${error.message}`); $('sourceSummary').textContent = 'アップロード失敗'; updateAvailability();}
    $('fileInput').value = '';
  }
  async function analyze() {
    if ($('analyzeButton').disabled) return;
    video.pause(); clearResults(); setBusy(true); setStatus('ANALYZING', 'running');
    if (matchMedia('(max-width:620px)').matches) $('videoStage').scrollIntoView({block: 'center'});
    $('progressText').textContent = '解析を準備しています'; $('progressBar').value = 0;
    try {
      const job = await api('/api/jobs', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({video_id:state.source.id,detector_mode:$('detectorMode').value,config:getConfig()})});
      state.job = job.id; pollJob(job.id);
    } catch (error) {setBusy(false); setStatus('ERROR','error'); toast(`解析を開始できませんでした: ${error.message}`);}
  }
  async function pollJob(id) {
    try {
      const job = await api(`/api/jobs/${id}`);
      $('progressBar').value = finite(job.progress, 0);
      $('progressText').textContent = job.status === 'queued' ? '解析開始を待っています' : `映像を解析中 ${Math.round(finite(job.progress,0) * 100)}%`;
      if (job.status === 'failed') throw new Error(job.error || '解析に失敗しました。');
      if (job.status !== 'completed') {setTimeout(() => pollJob(id), 650); return;}
      const result = await api(job.result_url);
      state.result = result; state.frames = result.frames || []; state.events = (result.events || []).slice().sort((a,b) => a.timestamp-b.timestamp);
      state.dirty = false; state.lastTableKey = ''; $('dirtyNotice').hidden = true; setBusy(false); setStatus('READY','running');
      const meta = result.metadata || {};
      const modelBytes = Number.isInteger(meta.model_file_bytes) ? ` | ${meta.model_file_bytes.toLocaleString('ja-JP')} bytes` : '';
      $('modelName').textContent = `MODEL: ${meta.model_name || result.model_name || result.detector_mode || $('detectorMode').selectedOptions[0].textContent}${modelBytes}`;
      $('deviceName').textContent = meta.device || 'CPU';
      if (meta.credit || meta.license) $('creditLine').textContent = [meta.credit,meta.license].filter(Boolean).join(' · ');
      document.querySelectorAll('[data-export]').forEach(b => b.disabled = b.dataset.export === 'video' ? !result.output_video_url : false);
      $('chartEmpty').hidden = state.frames.length > 0;
      video.currentTime = 0; updateStats(frameAt(0));
      video.play().catch(() => {});
    } catch (error) {setBusy(false);setStatus('ERROR','error');toast(`解析できませんでした: ${error.message}`);}
  }
  function frameAt(timestamp) {
    let lo=0, hi=state.frames.length-1, answer=null;
    while (lo<=hi) {const mid=(lo+hi)>>1;const frame=state.frames[mid];const t=finite(frame.timestamp, finite(frame.frame_index,0) / finite(state.source?.fps,25));if(t<=timestamp+0.0001){answer=frame;lo=mid+1;}else hi=mid-1;}
    return answer;
  }
  function updateStats(frame) {
    const elapsed = finite(video.currentTime,0);
    const occurred = state.events.filter(e => finite(e.confirmed_at,finite(e.timestamp,Infinity)) <= elapsed+0.0001);
    const tracks = frame?.tracks || frame?.detections || [];
    const total = state.result ? finite(frame?.total, occurred.length) : null;
    $('totalCount').textContent = number(total);
    const detected = Array.isArray(frame?.detections) ? frame.detections.length : tracks.filter(t => t.observed !== false).length;
    $('visibleCount').textContent = state.result ? number(detected) : '—';
    const window = Math.min(60,elapsed);
    const recent = occurred.filter(e=>e.timestamp>Math.max(0,elapsed-60) || (elapsed<60 && e.timestamp===0));
    const rate = state.result && window >= 1 ? recent.length/window*60 : (state.result ? 0 : null);
    $('minuteRate').textContent = number(rate,1); $('hourRate').textContent = number(rate===null?null:rate*60);
    $('rateWindow').textContent = state.result ? `観測 ${number(window,1)} 秒 / 通過 ${recent.length} 本から換算` : '直近60秒・初期は観測時間で換算';
    const metrics = frame?.metrics || {};
    const global = state.result?.metrics || state.result?.performance || state.result?.benchmark || {};
    let latency = finite(metrics.inference_latency_ms, finite(metrics.inference_ms, finite(metrics.latency_ms, finite(global.mean_inference_ms, finite(global.mean_latency_ms)))));
    let fps = finite(metrics.inference_fps, finite(global.inference_fps, finite(global.fps,latency>0?1000/latency:null)));
    $('inferenceFps').textContent = number(fps,1); $('latency').textContent = number(latency,1);
    $('eventTotal').textContent = `${occurred.length} EVENTS`;
    const key = `${state.result?.job_id}:${occurred.length}`;
    if (key !== state.lastTableKey) {
      state.lastTableKey = key; const tbody = $('eventRows'); tbody.replaceChildren();
      if (!occurred.length) {const row=tbody.insertRow();const cell=row.insertCell();cell.colSpan=3;cell.className='empty-row';cell.textContent=state.result?'まだ通過イベントはありません':'解析待ち';}
      occurred.slice(-8).reverse().forEach((event,i)=>{
        const row=tbody.insertRow(); [stamp(event.timestamp),`#${event.track_id ?? event.id ?? '—'}`,number(event.count ?? occurred.length-i)].forEach(value=>row.insertCell().textContent=value);
      });
    }
  }
  function sizeCanvas(el, context) {
    const rect=el.getBoundingClientRect(), dpr=window.devicePixelRatio||1;
    const w=Math.max(1,Math.round(rect.width*dpr)),h=Math.max(1,Math.round(rect.height*dpr));
    if(el.width!==w||el.height!==h){el.width=w;el.height=h;}
    context.setTransform(dpr,0,0,dpr,0,0);return [rect.width,rect.height];
  }
  function drawOverlay(frame) {
    const [w,h]=sizeCanvas(canvas,ctx);ctx.clearRect(0,0,w,h);
    if(!state.source)return;
    const cfg = state.edit || !state.result ? getConfig() : (state.result.config || getConfig());
    const roi=cfg.roi||[0,0,1,1];
    ctx.strokeStyle='#b2ccdf70';ctx.lineWidth=1;ctx.setLineDash([5,5]);ctx.strokeRect(roi[0]*w,roi[1]*h,roi[2]*w,roi[3]*h);ctx.setLineDash([]);
    const a=cfg.line.a,b=cfg.line.b;
    const ax=a[0]*w,ay=a[1]*h,bx=b[0]*w,by=b[1]*h,dx=bx-ax,dy=by-ay,len=Math.hypot(dx,dy);
    const nx=-dy/len*cfg.line.direction,ny=dx/len*cfg.line.direction,mx=(ax+bx)/2,my=(ay+by)/2;
    ctx.strokeStyle='#58e2b6';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(bx,by);ctx.stroke();
    ctx.fillStyle='#58e2b6';for(const [x,y] of [[ax,ay],[bx,by]]){ctx.beginPath();ctx.arc(x,y,3,0,Math.PI*2);ctx.fill();}
    const ar=24;ctx.beginPath();ctx.moveTo(mx-nx*ar,my-ny*ar);ctx.lineTo(mx+nx*ar,my+ny*ar);ctx.stroke();
    ctx.beginPath();ctx.moveTo(mx+nx*ar,my+ny*ar);ctx.lineTo(mx+nx*(ar-8)-ny*5,my+ny*(ar-8)+nx*5);ctx.lineTo(mx+nx*(ar-8)+ny*5,my+ny*(ar-8)-nx*5);ctx.closePath();ctx.fill();
    if(frame&&!state.edit){
      const fw=state.result?.metadata?.width||state.source.width,fh=state.result?.metadata?.height||state.source.height;
      for(const tr of frame.tracks||frame.detections||[]){
        if(!Array.isArray(tr.bbox)||tr.bbox.length<4)continue;
        const bbox=tr.bbox,normalized=state.result?.metadata?.bbox_coordinates==='normalized';
        const sx=normalized?w:w/fw,sy=normalized?h:h/fh;
        const x=bbox[0]*sx,y=bbox[1]*sy,bw=(bbox[2]-bbox[0])*sx,bh=(bbox[3]-bbox[1])*sy;
        const counted=Boolean(tr.counted);ctx.strokeStyle=counted?'#58e2b6':'#69bdf5';ctx.lineWidth=1.6;
        ctx.globalAlpha=tr.observed===false?.4:1;ctx.setLineDash(tr.observed===false?[4,3]:[]);ctx.strokeRect(x,y,bw,bh);ctx.setLineDash([]);
        const label=`#${tr.id??'?'}${tr.score!==undefined?' · '+Math.round(tr.score*100)+'%':''}`;
        ctx.font='10px system-ui,sans-serif';const labelW=ctx.measureText(label).width+10,ty=Math.max(15,y),tx=Math.min(Math.max(0,x),Math.max(0,w-labelW));
        ctx.fillStyle=counted?'#123c2fe8':'#0b2c43e8';ctx.fillRect(tx,ty-15,labelW,15);ctx.fillStyle=counted?'#79f6ca':'#a5dfff';ctx.fillText(label,tx+5,ty-4);
      }
      ctx.globalAlpha=1;
    }
    if(state.drag){const p=state.drag;ctx.strokeStyle='#e8bb68';ctx.setLineDash([4,4]);ctx.lineWidth=2;ctx.beginPath();if(state.edit==='line'){ctx.moveTo(p.start[0]*w,p.start[1]*h);ctx.lineTo(p.end[0]*w,p.end[1]*h);}else{ctx.rect(Math.min(p.start[0],p.end[0])*w,Math.min(p.start[1],p.end[1])*h,Math.abs(p.end[0]-p.start[0])*w,Math.abs(p.end[1]-p.start[1])*h);}ctx.stroke();ctx.setLineDash([]);}
  }
  function drawChart() {
    const [w,h]=sizeCanvas(chart,chartCtx), c=chartCtx;c.clearRect(0,0,w,h);
    const left=32,top=8,right=10,bottom=23,pw=w-left-right,ph=h-top-bottom;
    const maxCount=Math.max(1,state.events.length),duration=finite(state.result?.metadata?.duration,finite(video.duration,1))||1;
    c.font='8px system-ui,sans-serif';c.lineWidth=1;
    for(let i=0;i<=4;i++){const y=top+ph*(1-i/4);c.strokeStyle='#223341';c.beginPath();c.moveTo(left,y);c.lineTo(w-right,y);c.stroke();if(state.result){c.fillStyle='#637e94';c.textAlign='right';c.fillText(number(Math.round(maxCount*i/4)),left-7,y+3);}}
    if(!state.result)return;
    for(let i=0;i<=4;i++){const x=left+pw*i/4;c.fillStyle='#637e94';c.textAlign=i===0?'left':i===4?'right':'center';c.fillText(time(duration*i/4),x,h-5);}
    c.strokeStyle='#58e2b6';c.lineWidth=1.7;c.beginPath();c.moveTo(left,top+ph);let count=0;
    for(const event of state.events){const x=left+Math.min(1,event.timestamp/duration)*pw;c.lineTo(x,top+ph*(1-count/maxCount));count++;c.lineTo(x,top+ph*(1-count/maxCount));}
    c.lineTo(left+pw,top+ph*(1-count/maxCount));c.stroke();
    const x=left+Math.min(1,video.currentTime/duration)*pw;c.strokeStyle='#b6cbd377';c.setLineDash([3,4]);c.beginPath();c.moveTo(x,top);c.lineTo(x,top+ph);c.stroke();c.setLineDash([]);
  }
  function render() {const frame=frameAt(video.currentTime);drawOverlay(frame);updateStats(frame);drawChart();requestAnimationFrame(render);}
  function setEdit(mode) {
    state.edit=mode;state.drag=null;canvas.classList.toggle('editing',Boolean(mode));$('editBadge').hidden=!mode;
    $('editLine').classList.toggle('selected',mode==='line');$('editRoi').classList.toggle('selected',mode==='roi');
    $('editBadge').textContent=mode==='line'?'始点から終点へドラッグ':'ROIの対角をドラッグ';
    if (mode) {
      video.pause();
      if (matchMedia('(max-width:620px)').matches) $('videoStage').scrollIntoView({block: 'center'});
    }
  }
  const pointer = event => {const r=canvas.getBoundingClientRect();return [clamp((event.clientX-r.left)/r.width),clamp((event.clientY-r.top)/r.height)];};
  canvas.addEventListener('pointerdown',e=>{if(!state.edit||!state.source)return;canvas.setPointerCapture(e.pointerId);state.drag={start:pointer(e),end:pointer(e)};});
  canvas.addEventListener('pointermove',e=>{if(state.drag)state.drag.end=pointer(e);});
  canvas.addEventListener('pointerup',e=>{
    if(!state.drag)return;const {start}=state.drag, end=pointer(e);
    const dx=Math.abs(start[0]-end[0]), dy=Math.abs(start[1]-end[1]);
    if((state.edit==='roi' ? Math.min(dx,dy) : Math.hypot(dx,dy))<0.01){
      state.drag=null;toast('もう少し大きくドラッグしてください。');return;
    }
    if(state.edit==='line'){$('lineAx').value=start[0].toFixed(3);$('lineAy').value=start[1].toFixed(3);$('lineBx').value=end[0].toFixed(3);$('lineBy').value=end[1].toFixed(3);}
    else{state.config.roi=[Math.min(start[0],end[0]),Math.min(start[1],end[1]),Math.abs(start[0]-end[0]),Math.abs(start[1]-end[1])];roiSummary();}
    dirty();setEdit(null);
  });
  canvas.addEventListener('pointercancel',()=>state.drag=null);
  $('editLine').onclick=()=>setEdit(state.edit==='line'?null:'line');$('editRoi').onclick=()=>setEdit(state.edit==='roi'?null:'roi');
  $('clearRoi').onclick=()=>{state.config.roi=[0,0,1,1];roiSummary();dirty();};
  controls.forEach(id=>$(id).addEventListener('input',dirty));
  $('detectorMode').addEventListener('change',()=>{
    const value = modelThreshold(state.config, $('detectorMode').value);
    if (value !== null) $('threshold').value = value;
    updateAvailability();
    dirty();
  });
  $('sampleSelect').onchange=()=>chooseSource(state.videos.find(v=>v.id===$('sampleSelect').value));
  $('fileInput').onchange=e=>upload(e.target.files[0]);
  $('dropzone').addEventListener('dragover',e=>{e.preventDefault();$('dropzone').classList.add('dragover');});
  $('dropzone').addEventListener('dragleave',()=>$('dropzone').classList.remove('dragover'));
  $('dropzone').addEventListener('drop',e=>{e.preventDefault();$('dropzone').classList.remove('dragover');upload(e.dataTransfer.files[0]);});
  $('analyzeButton').onclick=analyze;
  $('playButton').onclick=()=>video.paused?video.play().catch(e=>toast(e.message)):video.pause();
  $('playbackRate').onchange=()=>video.playbackRate=+$('playbackRate').value;
  $('resetButton').onclick=()=>{video.pause();video.currentTime=0;state.lastTableKey='';updateStats(frameAt(0));setStatus(state.result?'READY':'STANDBY',state.result?'running':'');};
  $('seek').oninput=()=>{if(Number.isFinite(video.duration))video.currentTime=+$('seek').value*video.duration;};
  video.addEventListener('loadedmetadata',()=>{$('playButton').disabled=false;$('seek').disabled=false;});
  video.addEventListener('play',()=>{$('playButton').textContent='Ⅱ';$('playButton').setAttribute('aria-label','一時停止');if(state.result)setStatus('PLAYING','running');});
  video.addEventListener('pause',()=>{$('playButton').textContent='▶';$('playButton').setAttribute('aria-label','再生');if(state.result&&!state.busy)setStatus(video.ended?'COMPLETED':'PAUSED');});
  video.addEventListener('timeupdate',()=>{$('timeLabel').textContent=`${time(video.currentTime)} / ${time(video.duration)}`;$('seek').value=Number.isFinite(video.duration)&&video.duration>0?video.currentTime/video.duration:0;});
  video.addEventListener('error',()=>{if(state.source)toast('このブラウザで映像を再生できません。MP4 / H.264 形式を選んでください。解析処理では他の形式も利用できます。');});
  document.querySelectorAll('[data-export]').forEach(button=>button.onclick=()=>{if(!state.job)return;const kind=button.dataset.export;const a=document.createElement('a');a.href=kind==='video'?`/api/jobs/${state.job}/video`:`/api/jobs/${state.job}/export/${kind}`;a.download='';a.click();});
  $('helpButton').onclick=()=>$('helpDialog').showModal();$('closeHelp').onclick=()=>$('helpDialog').close();
  async function updateSystem() {
    try {const s=await api('/api/system');$('cpuUsage').textContent=number(s.cpu_percent,1);$('memoryUsage').textContent=number(s.memory_mb,0);$('gpuUsage').textContent=s.gpu_percent===null?'未測定':`${number(s.gpu_percent,1)} %`;$('connectionDot').className='status-dot online';$('connectionText').textContent='ローカル接続';}
    catch(_){$('connectionDot').className='status-dot';$('connectionText').textContent='接続なし';}
    setTimeout(updateSystem,2500);
  }
  async function init() {
    try {
      const [configuration,samples]=await Promise.all([api('/api/config'),api('/api/samples')]);
      state.defaults = configuration.config;
      state.modes = configuration.modes || [];
      if (state.modes.length) {
        $('detectorMode').replaceChildren();
        for (const mode of state.modes) {
          const option = document.createElement('option');
          option.value = mode.id;
          const size = Number.isInteger(mode.model_file_bytes) ? ' · ' + number(mode.model_file_bytes) + ' B' : '';
          option.textContent = mode.name + (mode.available === false ? ' · 要セットアップ' : size);
          $('detectorMode').append(option);
        }
      }
      if (matchMedia('(max-width:620px)').matches) $('geometrySettings').open = false;
      applyConfig(state.defaults);
      updateAvailability();
      $('sampleSelect').replaceChildren();
      const list=samples.videos||[];const priority=v=>/^capping\.webm$/i.test(v.name)?0:/^capping\.mp4$/i.test(v.name)?1:2;list.sort((a,b)=>priority(a)-priority(b)||a.name.localeCompare(b.name));
      if(!list.length){const o=document.createElement('option');o.value='';o.textContent='サンプルなし・動画をアップロード';$('sampleSelect').append(o);}
      for(const item of list)addSource(item,false);if(list.length){$('sampleSelect').value=list[0].id;chooseSource(list[0]);}
    }catch(error){toast(`初期化できませんでした: ${error.message}`);state.defaults = {}; applyConfig(state.defaults);}
    updateSystem();render();
  }
  init();
})();
