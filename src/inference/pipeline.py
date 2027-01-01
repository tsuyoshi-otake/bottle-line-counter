"""Video → ROI → real detector → identities → directional event counter.

Every decoded frame is processed. Runtime initialization and video encoding are
reported separately from the per-frame detector/tracker/count latency.
"""
import os
os.environ['ORT_DISABLE_TELEMETRY']='1'
import csv,json,time,hashlib,subprocess,collections,unicodedata
from functools import lru_cache
from pathlib import Path
import cv2,numpy as np,psutil
from src.tracking import MotionTracker
from src.counting import LineCounter

ROOT=Path(__file__).resolve().parents[2]
FULL_FRAME_MODES={'yolox','yolox_finetuned','yolox_v2','yolox_adaptive_v2'}


def create_detector(mode,config,model_path=None,threshold=None):
    kwargs={'threshold':float(config.get('detection_threshold',.35)) if threshold is None else threshold,'threads':int(config.get('threads',4)),'input_size':int(config.get('input_size',640))}
    if mode in ('tiny5k','tiny5k_features'):
        default='models/v3/selected.bin' if mode=='tiny5k' else 'models/v3/features_selected.bin'
        path=Path(model_path or config.get('model_paths',{}).get(mode) or config.get('model_path') or default)
        if not path.is_absolute():path=ROOT/path
        # The compact file carries its own default threshold and preprocessing.
        # Explicit user thresholds remain supported, without a sidecar weight file.
        kwargs['threshold']=config.get('detection_threshold') if threshold is None else threshold
        kwargs.pop('input_size',None)
        if mode=='tiny5k_features':
            from src.detection.tiny5k_features import Tiny5KFeaturesDetector
            return Tiny5KFeaturesDetector(path,**kwargs)
        from src.detection.tiny5k import Tiny5kDetector
        return Tiny5kDetector(path,**kwargs)
    if mode in ('standard_v2','overflow_v2','bottlenet_v2','yolox_v2','yolox_adaptive_v2'):
        default=('models/v2/yolox_rect512_adaptive.onnx' if mode=='yolox_adaptive_v2' else
                 'models/v2/yolox_rect512.onnx' if mode=='yolox_v2' else f'models/v2/{mode}.onnx')
        path=Path(model_path or config.get('model_paths',{}).get(mode) or config.get('model_path') or default)
        if not path.is_absolute():path=ROOT/path
        if mode=='yolox_v2':
            from src.detection.yolox_v2 import YOLOXV2Detector
            return YOLOXV2Detector(path,**kwargs)
        if mode=='yolox_adaptive_v2':
            from src.detection.yolox_adaptive_v2 import YOLOXAdaptiveV2Detector
            return YOLOXAdaptiveV2Detector(path,**kwargs)
        from src.detection.bottlenet_v2 import BottleNetV2Detector
        kwargs.pop('input_size',None)
        return BottleNetV2Detector(path,**kwargs)
    if mode in ('overflow','standard'):
        from src.detection.overflow import OverflowDetector
        detector=OverflowDetector(model_path or ROOT/'models'/f'{mode}_bottle.onnx',**kwargs)
        if mode=='standard':detector.name='BottleNet / learned spatial convolution'
        return detector
    if mode in ('yolox','yolox_finetuned'):
        from src.detection.yolox import YOLOXDetector
        detector=YOLOXDetector(model_path or ROOT/'models'/('yolox_capping_head.onnx' if mode=='yolox_finetuned' else 'yolox_s.onnx'),**kwargs)
        if mode=='yolox_finetuned':detector.name='YOLOX-S / reviewed capping head adaptation'
        return detector
    if mode=='opencv':
        from src.baseline import OpenCVDetector
        return OpenCVDetector(**kwargs)
    raise ValueError(f'Unknown detector mode: {mode}')


def make_tracker(config):
    implementation=config.get('implementation','motion')
    if implementation=='robust_v2':
        from src.tracking.robust import RobustMotionTracker
        return RobustMotionTracker(config)
    if implementation=='motion':return MotionTracker(config)
    raise ValueError(f'Unknown tracker implementation: {implementation}')


def infer_frame(detector,frame,mode,config):
    """Return source-pixel detections with the same ROI policy as video inference."""
    x0,y0,x2,y2=roi_pixels(config,frame.shape[1],frame.shape[0])
    full=mode in FULL_FRAME_MODES
    out=detector.predict(frame if full else frame[y0:y2,x0:x2])
    if len(out):
        if full:
            centers=(out[:,:2]+out[:,2:4])/2
            out=out[(centers[:,0]>=x0)&(centers[:,0]<x2)&(centers[:,1]>=y0)&(centers[:,1]<y2)]
        else:
            out=out.copy();out[:,[0,2]]+=x0;out[:,[1,3]]+=y0
    return out


def roi_pixels(config,width,height):
    roi=np.asarray(config.get('roi',[0,0,1,1]),float)
    if roi.shape!=(4,) or not np.isfinite(roi).all() or np.any(roi<0) or np.any(roi[2:]<=0) or roi[0]+roi[2]>1.000001 or roi[1]+roi[3]>1.000001:
        raise ValueError('roi must be normalized [x,y,width,height] inside the frame')
    x=round(roi[0]*width);y=round(roi[1]*height);x2=min(width,round((roi[0]+roi[2])*width));y2=min(height,round((roi[1]+roi[3])*height))
    if x2-x<2 or y2-y<2:raise ValueError('ROI too small')
    return x,y,x2,y2


def make_counter(config,width,height):
    line=config.get('line',{'a':[.5,.1],'b':[.5,.9],'direction':1,'hysteresis':.008})
    cfg=dict(config.get('counting',{}))
    cfg.update(line=[[line['a'][0]*width,line['a'][1]*height],[line['b'][0]*width,line['b'][1]*height]],direction=line.get('direction',1),hysteresis_px=max(.1,line.get('hysteresis',.008)*min(width,height)),anchor=config.get('anchor','center'))
    return LineCounter(cfg)


@lru_cache(maxsize=64)
def _credit_footer_layout(width,source_credit,source_url,license_url):
    """Wrap only supplied attribution metadata; never infer a source/license."""
    font=cv2.FONT_HERSHEY_SIMPLEX;scale=max(.45,min(.75,width/1920*.65))
    margin=max(8,round(width*.012));available=max(1,width-margin*2);lines=[]
    texts=[]
    for label,value in [('Source',source_credit),('Source URL',source_url),('License',license_url)]:
        if value:
            ascii_value=unicodedata.normalize('NFKD',str(value).replace('—',' - ').replace('–','-')).encode('ascii','ignore').decode('ascii')
            texts.append(f'{label}: '+ ' '.join(ascii_value.split()))
    if texts:texts.append('Modified: detection/tracking overlays; audio omitted')
    for text in texts:
        current=''
        for character in text:
            candidate=current+character
            if current and cv2.getTextSize(candidate,font,scale,1)[0][0]>available:
                lines.append(current.rstrip());current=character.lstrip()
            else:current=candidate
        if current:lines.append(current.rstrip())
    line_height=max(19,round(29*scale/.65))
    return tuple(lines),scale,margin,line_height


def _draw_source_footer(frame,config):
    h,w=frame.shape[:2]
    fields=tuple(str(config.get(key) or '').strip() for key in ('source_credit','source_url','license_url'))
    if not any(fields):return frame
    lines,scale,margin,line_height=_credit_footer_layout(w,*fields)
    height=line_height*len(lines)+margin
    top=max(0,h-height)
    cv2.rectangle(frame,(0,top),(w,h),(22,29,38),-1)
    for i,text in enumerate(lines):
        cv2.putText(frame,text,(margin,top+line_height*(i+1)-5),cv2.FONT_HERSHEY_SIMPLEX,scale,(222,231,239),1,cv2.LINE_AA)
    return frame


def draw_overlay(frame,tracks,config,count,metrics,model_name):
    h,w=frame.shape[:2];line=config.get('line',{});scale=max(.5,w/1920)
    for tr in tracks:
        if not tr.get('confirmed',True):continue
        color=(81,213,112) if tr.get('counted') else (235,188,59) if tr.get('observed',True) else (125,125,125)
        x1,y1,x2,y2=[int(round(q)) for q in tr['bbox']]
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,max(1,int(3*scale)))
        cv2.putText(frame,f'ID {tr["id"]}  {tr["score"]:.2f}',(max(0,x1),max(24,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.65*scale,color,max(1,round(2*scale)))
    if line:
        a=np.array(line['a'])*[w,h];b=np.array(line['b'])*[w,h]
        cv2.line(frame,tuple(a.astype(int)),tuple(b.astype(int)),(0,228,245),max(2,round(3*scale)))
        mid=(a+b)/2;delta=b-a;normal=np.array([-delta[1],delta[0]])/(np.linalg.norm(delta)+1e-9)*line.get('direction',1)
        cv2.arrowedLine(frame,tuple((mid-normal*45*scale).astype(int)),tuple((mid+normal*45*scale).astype(int)),(0,228,245),max(2,round(3*scale)),tipLength=.3)
    cv2.rectangle(frame,(0,0),(w,int(93*scale)),(22,29,38),-1)
    cv2.putText(frame,f'BOTTLE LINE  |  COUNT {count:04d}',(int(22*scale),int(38*scale)),cv2.FONT_HERSHEY_SIMPLEX,.92*scale,(240,247,251),max(1,round(2*scale)))
    label=f'{model_name}  |  infer {metrics["inference_fps"]:.1f} FPS  |  {metrics["inference_latency_ms"]:.1f} ms'
    cv2.putText(frame,label,(int(22*scale),int(71*scale)),cv2.FONT_HERSHEY_SIMPLEX,.58*scale,(157,180,199),max(1,round(1*scale)))
    return _draw_source_footer(frame,config)


def _finalize_encoder(encoder,error_file,*,abort=False,timeout_s=60):
    """Close a pipe, reap FFmpeg, and always close its log.

    Return an exception instead of raising here so callers can preserve the
    original inference/write exception. A timeout escalates terminate -> kill.
    """
    failure=None
    try:
        if encoder is None:return None
        if abort and encoder.poll() is None:encoder.terminate()
        try:
            if encoder.stdin is not None:encoder.stdin.close()
        except (BrokenPipeError,OSError) as exc:
            failure=RuntimeError(f'FFmpeg input pipe failed: {exc}')
            if encoder.poll() is None:encoder.terminate()
        try:
            encoder.wait(timeout=5 if abort else timeout_s)
        except subprocess.TimeoutExpired:
            failure=RuntimeError('FFmpeg did not exit after its input was closed')
            if encoder.poll() is None:encoder.terminate()
            try:
                encoder.wait(timeout=5)
            except subprocess.TimeoutExpired:
                encoder.kill();encoder.wait(timeout=5)
        if encoder.returncode not in (0,None) and failure is None:
            failure=RuntimeError(f'FFmpeg exited with status {encoder.returncode}')
    except Exception as exc:
        failure=failure or RuntimeError(f'FFmpeg cleanup failed: {exc}')
        # Even a failure during pipe close/terminate must not orphan a child.
        if encoder is not None:
            try:
                if encoder.poll() is None:encoder.kill()
                encoder.wait(timeout=5)
            except Exception:
                pass
    finally:
        if error_file is not None:error_file.close()
    return failure


class VideoProcessor:
    def __init__(self,config,detector_mode='overflow',model_path=None):
        self.config=dict(config);self.mode=detector_mode;self.model_path=model_path

    def process_video(self,input_path,output_dir,progress_callback=None):
        source=Path(input_path).resolve();dest=Path(output_dir).resolve();dest.mkdir(parents=True,exist_ok=True)
        if not source.is_file():raise FileNotFoundError(source)
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened():cap.release();raise ValueError('Video could not be decoded')
        fps=float(cap.get(cv2.CAP_PROP_FPS));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps<=0 or width<2 or height<2:cap.release();raise ValueError('Invalid video metadata')
        encoder=None;error_file=None;video_path=dest/'annotated.mp4';encoding_started=False;processing_error=None
        try:
            cfg=self.config;x0,y0,x2,y2=roi_pixels(cfg,width,height);cv2.setNumThreads(1)
            tracking=dict(cfg.get('tracking',{}));high=float(cfg.get('detection_threshold',.35));low=min(float(tracking.get('low_threshold',.1)),high)
            tracking.update(high_threshold=high,low_threshold=low)
            init_start=time.perf_counter();detector=create_detector(self.mode,cfg,self.model_path,low)
            tracker=make_tracker(tracking);counter=make_counter(cfg,width,height);init_ms=(time.perf_counter()-init_start)*1000
            frames=[];latencies=[];detector_ms=[];peak_rss=0;process=psutil.Process();process.cpu_percent(None);rolling=collections.deque(maxlen=30)
            start_frame=max(0,round(float(cfg.get('start_s',0))*fps));end_frame=min(expected,round(float(cfg.get('end_s',expected/fps))*fps)) if expected>0 else None
            if expected<=0 and cfg.get('end_s') is not None:end_frame=round(float(cfg['end_s'])*fps)
            if start_frame:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame):raise RuntimeError(f'Video seek failed for frame {start_frame}')
                position=float(cap.get(cv2.CAP_PROP_POS_FRAMES))
                if not np.isfinite(position) or abs(position-start_frame)>.5:
                    raise RuntimeError(f'Video seek landed at frame {position}, requested {start_frame}')
            write_video=bool(cfg.get('write_video',True))
            if write_video:
                error_file=open(dest/'ffmpeg.log','wb')
                encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(video_path)],stdin=subprocess.PIPE,stderr=error_file)
                encoding_started=True
            started=time.perf_counter();frame_i=start_frame;cpu_value=None
            while end_frame is None or frame_i<end_frame:
                ok,frame=cap.read()
                if not ok:
                    if expected>0 and end_frame is not None and frame_i<end_frame:
                        raise RuntimeError(f'Decoding stopped at frame {frame_i}, before expected interval end {end_frame}; input may be truncated or frame-count metadata may be incorrect')
                    break
                timestamp=frame_i/fps;begin=time.perf_counter()
                full_frame_model=self.mode in FULL_FRAME_MODES
                low_detections=detector.predict(frame if full_frame_model else frame[y0:y2,x0:x2])
                det_time=(time.perf_counter()-begin)*1000
                if len(low_detections):
                    if full_frame_model:
                        centers=(low_detections[:,:2]+low_detections[:,2:4])/2
                        valid=(centers[:,0]>=x0)&(centers[:,0]<x2)&(centers[:,1]>=y0)&(centers[:,1]<y2)
                        low_detections=low_detections[valid]
                    else:
                        low_detections[:,[0,2]]+=x0;low_detections[:,[1,3]]+=y0
                tracks=tracker.update(low_detections,timestamp);events=counter.update(tracks,timestamp)
                for tr in tracks:tr['counted']=tr['id'] in counter.counted_ids
                lat=(time.perf_counter()-begin)*1000;rolling.append(lat);latencies.append(lat);detector_ms.append(det_time)
                rss=process.memory_info().rss;peak_rss=max(peak_rss,rss)
                if (frame_i-start_frame)%15==0:cpu_value=process.cpu_percent(None)
                elapsed=(frame_i-start_frame+1)/fps;window=min(60,elapsed)
                recent=sum(e['timestamp']>=timestamp-window for e in counter.events);rate=recent/window*60 if window else 0.
                metrics={'inference_latency_ms':lat,'detector_latency_ms':det_time,'inference_fps':1000/float(np.mean(rolling)),'video_fps':fps,'cpu_process_percent':cpu_value,'cpu_usage_percent':cpu_value/max(1,psutil.cpu_count() or 1) if cpu_value is not None else None,'gpu_usage_percent':None,'memory_rss_bytes':rss,'throughput_per_minute':rate,'throughput_per_hour':rate*60,'rate_observation_seconds':window}
                visible=[t for t in tracks if t['confirmed']]
                strong=low_detections[low_detections[:,4]>=high] if len(low_detections) else low_detections
                frames.append({'frame_index':frame_i,'timestamp':timestamp,'detections':strong.tolist(),'tracks':visible,'events':events,'total':counter.count,'metrics':metrics})
                if cfg.get('record_tracking_detections',False):
                    frames[-1]['tracking_detections']=low_detections.tolist()
                if encoder:
                    draw_overlay(frame,visible,cfg,counter.count,metrics,detector.name)
                    encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
                if progress_callback and (frame_i-start_frame)%10==0:
                    progress_callback({'progress':(frame_i-start_frame+1)/max(1,(end_frame or expected)-start_frame),'frame_index':frame_i,'timestamp':timestamp,'total':counter.count})
                frame_i+=1
            if not frames:raise ValueError('No frames decoded in selected interval')
        except BaseException as exc:
            processing_error=exc
            raise
        finally:
            cap.release()
            encoding_error=_finalize_encoder(encoder,error_file,abort=processing_error is not None)
            if (processing_error is not None or encoding_error is not None) and encoding_started:
                video_path.unlink(missing_ok=True)
            if encoding_error is not None and processing_error is None:
                raise RuntimeError(f'{encoding_error}; see {dest/"ffmpeg.log"}') from encoding_error
        wall=time.perf_counter()-started
        detector_path=getattr(detector,'model_path',None)
        model_metadata={}
        if detector_path is not None:
            model_file=Path(detector_path)
            model_metadata={'model_file_bytes':model_file.stat().st_size,
                            'model_sha256':hashlib.sha256(model_file.read_bytes()).hexdigest(),
                            'model_filename':model_file.name}
        result={'schema_version':'1.0','model_name':detector.name,'detector_mode':self.mode,'config':cfg,
                'metadata':{'width':width,'height':height,'fps':fps,'duration':expected/fps if expected>0 else None,'frame_count':expected,'processed_frames':len(frames),'start_frame':start_frame,'end_frame_exclusive':frame_i,'completion':'interval_end_reached' if end_frame is not None and frame_i>=end_frame else 'eof_with_unknown_total_frame_count','bbox_coordinates':'pixel_xyxy','source_filename':source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'preprocessing':'full frame aspect-preserving letterbox to static model input, ROI center filter' if self.mode in FULL_FRAME_MODES else 'ROI crop then centered aspect-preserving letterbox' if self.mode in ('standard_v2','overflow_v2','bottlenet_v2') else 'ROI crop then model resize','tracker_implementation':tracking.get('implementation','motion')},
                'frames':frames,'events':counter.events,'total_count':counter.count,'counter_diagnostics':counter.stats,
                'metrics':{'inference_fps':1000/float(np.mean(latencies)),'mean_inference_ms':float(np.mean(latencies)),'p50_inference_ms':float(np.percentile(latencies,50)),'p95_inference_ms':float(np.percentile(latencies,95)),'mean_detector_ms':float(np.mean(detector_ms)),'initialization_ms':init_ms,'wall_time_s':wall,'end_to_end_fps':len(frames)/wall,'peak_rss_bytes':peak_rss,'gpu_usage_percent':None,'gpu_measured':False,'threads':int(cfg.get('threads',4)),'batch_size':1,'precision':'FP32' if self.mode!='opencv' else 'uint8 classical','latency_scope':'ROI detection + tracking + count; excludes decode, overlay, encode and initialization'},
                'output_video':str(video_path) if write_video else None}
        result['metadata'].update(model_metadata)
        if self.mode in ('tiny5k','tiny5k_features'):
            result['metadata']['preprocessing']='Model binary-defined preprocessing applied to ROI crop'
            result['metadata']['model_size_scope']='All learned inference parameters, preprocessing and decoder settings, seeds and checksum; runtime code, environment ROI/line/tracker configuration, working memory and media excluded.'
            result['metrics']['precision']=getattr(detector,'precision','See model binary metadata; CPU FP32 arithmetic')
        (dest/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        with (dest/'events.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['event_id','track_id','timestamp','confirmed_at','count','score']);writer.writeheader()
            for event in counter.events:writer.writerow({k:event.get(k) for k in writer.fieldnames})
        if progress_callback:progress_callback({'progress':1.,'frame_index':frame_i-1,'timestamp':frames[-1]['timestamp'],'total':counter.count})
        return result
