"""Webcam, MediaPipe eye localization and optional ResNet18 inference.All camera operations run off Tk's main thread."""
from queue import Empty, Full
from pathlib import Path
import sys
import threading
import time
import zipfile
from datetime import datetime

import cv2
import numpy as np
from config import LANDMARK_MODEL
from eye_geometry import eye_aspect_ratios, extract_eye_regions
from alert_engine import AlertEngine, AlertSettings

METHODS = ('Google Pretrained — Blendshape', 'MediaPipe — EAR', 'Frozen ResNet18', 'Fine-tuned ResNet18', 'YOLO11n — Transfer Learning')
MODEL_SPECS = {
    METHODS[2]: ('resnet18', 'frozen', 'resnet18_frozen_best.pt'),
    METHODS[3]: ('resnet18', 'finetune', 'resnet18_finetune_best.pt'),
    METHODS[4]: ('yolo11n-cls', 'yolo', 'yolo11n_cls_best.pt'),
}

def select_live_checkpoint(method, options, models_dir, selected=''):
    """Choose a compatible local checkpoint, independent of Evaluation selection."""
    if method not in MODEL_SPECS:
        if method in METHODS[:2]: return ''
        raise ValueError('Unknown detection method')
    architecture, mode, filename = MODEL_SPECS[method]
    candidates = [(path, meta) for path, meta in options.values()
                  if path and Path(path).is_file() and meta.get('architecture') == architecture
                  and meta.get('mode') == mode]
    preferred = (Path(models_dir) / filename).resolve()
    for path, _ in candidates:
        if Path(path).resolve() == preferred: return path
    for path, _ in candidates:
        if selected and Path(path).resolve() == Path(selected).resolve(): return path
    if candidates:
        # Deterministic fallback, using validation only (never test accuracy).
        return sorted(candidates, key=lambda pair: (-(pair[1].get('val_accuracy') or 0), pair[0]))[0][0]
    raise ValueError(f'No compatible {method} checkpoint found. Expected {filename}. Train this model or import its checkpoint in Evaluation.')


def classifier_observation(pred, confidence):
    """Use the same bilateral confidence gate for both CNN architectures."""
    if set(pred) != {'Screen-left', 'Screen-right'}:
        return 'Uncertain', 'Waiting for both eye predictions'
    if any(label not in ('Open', 'Closed') or not np.isfinite(score) or not 0 <= score <= 1
           for label, score in pred.values()):
        return 'Uncertain', 'Invalid classifier prediction'
    if any(score < confidence for _, score in pred.values()):
        return 'Uncertain', f'At least one eye is below {confidence:.0%} confidence; timer resets'
    states = {label for label, _ in pred.values()}
    if len(states) != 1: return 'Uncertain', 'Eyes disagree; timer resets'
    return next(iter(states)), 'Both eye predictions agree'



def blink_scores(result, landmarks):
    """Map anatomical blendshape names to screen-relative eyes, as eye_geometry does."""
    shapes = getattr(result, 'face_blendshapes', None)
    if not shapes or len(landmarks) <= 362:
        return {}
    scores = {item.category_name: item.score for item in shapes[0]}
    pairs = []
    for name, a, b in [('eyeBlinkRight', 33, 133), ('eyeBlinkLeft', 362, 263)]:
        value = scores.get(name)
        if value is None or not np.isfinite(value) or not 0 <= value <= 1:
            return {}
        center = (landmarks[a].x + landmarks[b].x) / 2
        if not np.isfinite(center):
            return {}
        pairs.append((center, float(value)))
    pairs.sort()
    return {key: score for key, (_, score) in zip(('Screen-left', 'Screen-right'), pairs)}


def blink_states(scores, threshold):
    return {key: ('Closed' if value >= threshold else 'Open') for key, value in scores.items()}


class CameraWorker(threading.Thread):
    def __init__(self, index, events, checkpoint=None, confidence=.80,
                 caution=.5, warning=1.5, recovery=.3, ear_threshold=.20,
                 method=None, blink_threshold=.50, warning_events=None):
        super().__init__(name='A3_CameraWorker', daemon=True)
        self.index=index; self.events=events; self.warning_events=warning_events
        self.method = method or (METHODS[2] if checkpoint else METHODS[1])
        if self.method not in METHODS:
            raise ValueError('Unknown detection method')
        if self.method in METHODS[2:] and not checkpoint:
            raise ValueError('Selected classifier requires a trained checkpoint')
        self.checkpoint=checkpoint if self.method in METHODS[2:] else None
        self.blink_threshold=float(blink_threshold)
        if not 0 < self.blink_threshold < 1:
            raise ValueError('Blink threshold must be between 0 and 1')
        self.confidence=float(confidence)
        self.ear_threshold=float(ear_threshold)
        self.engine=AlertEngine(AlertSettings(float(caution),float(warning),float(recovery)))
        self.stop_event=threading.Event()

    def publish(self, kind, **kwargs):
        message={'kind':kind,**kwargs}
        try:
            self.events.put_nowait(message)
        except Full:
            try:self.events.get_nowait()
            except Empty:pass
            try:self.events.put_nowait(message)
            except Full:pass

    def run(self):
        camera=None; landmarker=None
        try:
            if not LANDMARK_MODEL.is_file() or not zipfile.is_zipfile(LANDMARK_MODEL):
                raise RuntimeError('MediaPipe model missing: run python download_model.py first.')
            import mediapipe as mp
            cnn=None;device=None
            if self.checkpoint:
                from resnet_model import load_model,predict_eyes
                cnn,device,meta=load_model(self.checkpoint)
                expected, mode, _ = MODEL_SPECS[self.method]
                if meta.get("architecture", "resnet18") != expected or meta.get("mode") != mode:
                    raise ValueError("Selected checkpoint does not match the live detection method")
                self.publish('log',message=f'Loaded trained classifier: {self.checkpoint} on {device}')
            else:
                self.publish('log',message=f'Detection method: {self.method} (no custom training needed)')
            opts=mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARK_MODEL)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1,
                min_face_detection_confidence=.5,min_face_presence_confidence=.5,
                min_tracking_confidence=.5,
                output_face_blendshapes=self.method == METHODS[0])
            landmarker=mp.tasks.vision.FaceLandmarker.create_from_options(opts)
            backends=[cv2.CAP_DSHOW,cv2.CAP_ANY] if sys.platform.startswith('win') else [cv2.CAP_ANY]
            for backend in backends:
                candidate=cv2.VideoCapture(self.index,backend)
                if candidate.isOpened():
                    camera=candidate;break
                candidate.release()
            if camera is None:
                raise RuntimeError(f'Cannot open camera index {self.index}; check Windows permissions and close Zoom/Teams.')
            camera.set(cv2.CAP_PROP_FRAME_WIDTH,640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
            self.publish('started',message=f'Camera {self.index} started')
            last_ms=0; last_end=None;fps=0.0; missing_reads=0
            while not self.stop_event.is_set():
                ok,frame=camera.read()
                if not ok or frame is None:
                    missing_reads+=1
                    if missing_reads>=7:
                        raise RuntimeError('Camera stopped returning frames')
                    time.sleep(.05)
                    continue
                missing_reads=0
                captured_at=time.monotonic()
                frame=cv2.flip(frame,1)
                rgb=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
                timestamp_ms=max(last_ms+1,int(time.monotonic()*1000))
                last_ms=timestamp_ms
                result=landmarker.detect_for_video(image,timestamp_ms)
                eyes={};pred={};ear={};estimated={};blink={};google_states={};observation='Uncertain'
                decision_detail=''
                face_found=bool(result.face_landmarks)
                if face_found:
                    landmarks=result.face_landmarks[0]
                    eyes=extract_eye_regions(frame,landmarks)
                    if len(eyes)==2:
                        ear={k:v for k,v in eye_aspect_ratios(landmarks,*frame.shape[1::-1]).items() if k in eyes}
                        estimated={k:('Closed' if v < self.ear_threshold else 'Open') for k,v in ear.items()}
                        if self.method == METHODS[1] and len(estimated)==2:
                            states=set(estimated.values())
                            if len(states)==1:
                                observation=next(iter(states))
                        if self.method == METHODS[0]:
                            blink=blink_scores(result,landmarks)
                            google_states=blink_states(blink,self.blink_threshold)
                            if len(google_states)==2 and len(set(google_states.values()))==1:
                                observation=next(iter(google_states.values()))
                        if cnn is not None:
                            pred=predict_eyes(cnn,device,{k:e.image for k,e in eyes.items()})
                            observation,decision_detail=classifier_observation(pred,self.confidence)
                status,duration,alarm=self.engine.update(observation,time.monotonic())
                if not face_found:
                    status='No Face'; decision_detail='No face detected; timer resets'
                elif len(eyes)!=2:
                    status='Eye Crop Unavailable'; decision_detail='Both eye crops required; timer resets'
                elif observation=='Uncertain':
                    status='Uncertain'
                now=time.perf_counter()
                if last_end is not None:
                    instant=1/max(.001,now-last_end)
                    fps=instant if not fps else .8*fps+.2*instant
                last_end=now
                self.publish('frame',frame=frame,captured_at=captured_at,timestamp=datetime.now().astimezone().isoformat(timespec='milliseconds'),eyes={key:val.image for key,val in eyes.items()},
                             pred=pred,ear=ear,estimated=estimated,observation=observation,status=status,
                             duration=duration,alarm=alarm,face_found=face_found,
                             fps=fps,model_loaded=cnn is not None,method=self.method,
                             blink=blink,google_states=google_states,decision_detail=decision_detail)
                if alarm:
                    method=self.method
                    details=dict(kind='alarm',warning_at=time.monotonic(),duration=duration,message=f'Prolonged eye closure ({method})',
                                 timestamp=datetime.now().astimezone().isoformat(timespec='milliseconds'),
                                 method=method,observation=observation,status=status,fps=fps,
                                 pred=pred,ear=ear,estimated=estimated,blink=blink,google_states=google_states)
                    if self.warning_events is not None:self.warning_events.put(details)
                    else:self.publish('alarm',duration=duration,message=details['message'])
        except Exception as exc:
            if not self.stop_event.is_set():
                self.publish('error',message=f'{type(exc).__name__}: {exc}')
        finally:
            if camera is not None:camera.release()
            if landmarker is not None:landmarker.close()
            self.publish('ended',message='Camera stopped')
