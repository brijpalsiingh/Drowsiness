"""4-tab Tkinter GUI. MediaPipe local eye localization; ResNet18 transfer-learning"""
from __future__ import annotations

import csv
import gc
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty, Queue
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import time
import sys
from uuid import uuid4
from live_measurements import MeasurementLog, snapshot, timestamp, describe, number

import cv2
from PIL import Image, ImageTk, ImageOps

from config import ROOT, CAPTURED, CHECKPOINT, LANDMARK_MODEL, OUTPUTS, MANIFESTS, MODELS
from camera_pipeline import CameraWorker, METHODS, MODEL_SPECS, select_live_checkpoint
from dataset_tools import prepare_sources, write_manifests, manifest_signature, UNKNOWN, EXTENSIONS, CLASS_ALIASES, display_label, display_counts
from train_model import train_network
from evaluate_model import evaluate
from evaluation_history import find_saved_metrics, METRIC_KEYS


GUI_BUILD = 'GUI v2.4 - automatic models and alarms'
ALARM_WAV = Path(__file__).resolve().with_name('driver_warning.wav')
CAMERA_VIEW_SIZE = (480, 360)  # Display only; camera capture remains 640 x 480.


def show_image(widget, bgr, cache, label, size=None):
    """Render with letterboxing; fixed target for webcam, optional for report plots."""
    if bgr is None or not widget.winfo_exists():
        return
    if size is None:
        w, h = max(70, widget.winfo_width()-8), max(70, widget.winfo_height()-8)
    else:
        w, h = size
    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    image = ImageOps.contain(image, (w, h), method=Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (w, h), '#1d2938')
    canvas.paste(image, ((w-image.width)//2, (h-image.height)//2))
    photo = ImageTk.PhotoImage(canvas)
    widget.configure(image=photo, text='')
    cache[label] = photo


def prepare_worker(jobs, sources, seed, mode):
    audit_path=OUTPUTS / ("dataset_duplicates_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".csv")
    try:
        splits,warnings,rejected,duplicates=prepare_sources(sources,seed,mode,audit_path=audit_path)
        write_manifests(splits,metadata={'mode':mode,'seed':seed,'subject_independence':all(r['subject']!=UNKNOWN for rows in splits.values() for r in rows),'warnings':warnings,'duplicate_audit':str(audit_path),'exact_duplicate_images_excluded':duplicates})
        summary='\n'.join(f'{k.upper()}: {len(v)} images | {display_counts(v)} | {len({x["subject"] for x in v}-{UNKNOWN})} known subjects' for k,v in splits.items())
        summary+=f'\nMode: {mode} | Unlabeled/rejected: {rejected} | Exact duplicates removed: {duplicates}'
        if warnings:summary+='\n'+'\n'.join(warnings)
        jobs.put({'kind':'dataset_ready','message':summary,'seed':seed,'mode':mode})
    except Exception as e:
        message=str(e)
        if audit_path.is_file() and str(audit_path) not in message:message+='\nDuplicate audit: '+str(audit_path)
        jobs.put({'kind':'dataset_error','message':message})


def train_worker(jobs, mode, epochs, batch, lr, stop_event):
    def notify(**payload):jobs.put(payload)
    try:
        output=train_network(mode,epochs,batch,lr,stop_event,notify)
        jobs.put({'kind':'training_done','data':output})
    except Exception as e:jobs.put({'kind':'training_error','message':f'{type(e).__name__}: {e}'})


def eval_worker(jobs, model):
    def notify(**payload):jobs.put(payload)
    try:jobs.put({'kind':'eval_done','data':evaluate(model,notify)})
    except Exception as e:jobs.put({'kind':'eval_error','message':f'{type(e).__name__}: {e}'})


class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f'Assignment 3 | Driver Alertness Monitoring | {GUI_BUILD}')
        # Fit the desktop; scrolling handles smaller windows and Windows display scaling.
        width = min(1160, max(640, self.winfo_screenwidth()-48))
        height = min(835, max(420, self.winfo_screenheight()-105))
        self.geometry(f'{width}x{height}')
        self.minsize(640, 420)
        self.configure(background='#eff3f7')
        self.events=Queue(maxsize=12)
        self.warning_events=Queue()
        self.live_log=None
        self.live_log_error=''
        try:self.live_log=MeasurementLog(OUTPUTS/'live_measurements.csv')
        except (OSError,ValueError) as exc:self.live_log_error=str(exc)
        self.live_snapshot=None
        self.live_run_id=''
        self.live_checkpoint=''
        self.last_capture_id=''
        self.jobs=Queue()
        self.camera=None
        self.training_thread=None
        self.eval_thread=None
        self.dataset_thread=None
        self.workers=[]
        self.poll_after=None
        self.capture_after=None
        self.layout_after=None
        self.train_stop=threading.Event()
        self.training=False
        self.evaluating=False
        self.camera_active=False
        self.closing=False
        self.current_frame=None
        self.current_eyes={}
        self.last_frame_at=0.0
        self.active_warning_seconds=1.5
        self.alarm_condition=False
        self.alarm_test_until=0.0
        self.alarm_notice_until=0.0
        self.alarm_backend=None
        self.alarm_next_bell=0.0
        self.capture_pending=None
        self.last_capture=[]
        self.preparing=False
        self.dataset_dirty=False
        self.model_options={}
        self.model_metrics={}
        self.saved_comparison={}
        self.matrix_path=None
        self.imported_models=set()
        self.photos={}
        self.dataset_sources=[]
        self.history=[]
        self.log_entries=[]
        self._init_style()
        self._build_header()
        self._build_footer()
        self._build_tabs()
        self.bind('<Configure>', self._queue_layout_refresh, add='+')
        self.notebook.bind('<<NotebookTabChanged>>', self._queue_layout_refresh, add='+')
        self._refresh_models()
        self._sync_operation_controls()
        self._log('Startup controls: '+self.operation_var.get()+' | Start Camera enabled='+str(not self.start_btn.instate(('disabled',))))
        self.protocol('WM_DELETE_WINDOW',self._close)
        self.poll_after=self.after(80,self._poll)

    def _init_style(self):
        s=ttk.Style(self)
        try:s.theme_use('clam')
        except tk.TclError:pass
        s.configure('TFrame',background='#eff3f7')
        s.configure('TLabel',background='#eff3f7',font=('Segoe UI',10),foreground='#203245')
        s.configure('TButton',font=('Segoe UI',10),padding=8)
        s.configure('Compact.TButton',font=('Segoe UI',10),padding=(6,3))
        s.configure('TNotebook',background='#eff3f7')
        s.configure('TNotebook.Tab',padding=(16,10),font=('Segoe UI Semibold',10))
        s.configure('TLabelframe',background='#eff3f7',padding=10)
        s.configure('TLabelframe.Label',background='#eff3f7',font=('Segoe UI Semibold',11))
        s.configure('Heading.TLabel',font=('Segoe UI Semibold',18))
        s.configure('Hint.TLabel',font=('Segoe UI',9),foreground='#657487')
        s.configure('Value.TLabel',font=('Segoe UI Semibold',13))

    def _build_header(self):
        header=ttk.Frame(self,padding=(12,6,12,4));header.grid(row=0,column=0,sticky='ew')
        title_row=ttk.Frame(header);title_row.pack(fill='x')
        ttk.Label(title_row,text='Driver Alertness Monitoring',style='Heading.TLabel').pack(side='left')
        ttk.Label(title_row,text=GUI_BUILD,style='Hint.TLabel').pack(side='right')
        ttk.Label(header,text='Google pretrained blendshapes / EAR / ResNet18 / YOLO11n | Educational prototype — stationary testing only',
                  style='Hint.TLabel').pack(anchor='w')

    def _build_tabs(self):
        self.notebook=ttk.Notebook(self)
        # Explicit root grid: the notebook receives only the usable client area.
        self.columnconfigure(0,weight=1)
        self.rowconfigure(1,weight=1)
        self.notebook.grid(row=1,column=0,sticky='nsew',padx=10,pady=(0,3))
        self.live_tab=ttk.Frame(self.notebook,padding=6)
        self.data_tab=ttk.Frame(self.notebook,padding=6)
        self.train_tab=ttk.Frame(self.notebook,padding=6)
        self.results_tab=ttk.Frame(self.notebook,padding=6)
        for widget,title in [(self.live_tab,'1  Live Monitoring'),(self.data_tab,'2  Dataset'),
                             (self.train_tab,'3  Training'),(self.results_tab,'4  Evaluation')]:
            self.notebook.add(widget,text=title)
        self.live_fixed=ttk.Frame(self.live_tab)
        self.live_fixed.grid(row=0,column=0,columnspan=2,sticky='ew')
        self.live_tab.rowconfigure(0,weight=0)
        self.live_body=self._scrollable_tab(self.live_tab,row=1)
        self.results_body=self._scrollable_tab(self.results_tab)
        self.bind("<MouseWheel>",self._tab_wheel,add="+")
        self.bind("<Button-4>",self._tab_wheel,add="+")
        self.bind("<Button-5>",self._tab_wheel,add="+")
        self._build_live()
        self._build_data()
        self._build_train()
        self._build_results()

    def _scrollable_tab(self, tab, row=0):
        """Keep the full requested content height, not the clipped viewport height."""
        tab.rowconfigure(row,weight=1)
        tab.columnconfigure(0,weight=1)
        canvas=tk.Canvas(tab,bg='#eff3f7',highlightthickness=0,bd=0,width=1,height=1)
        vertical=ttk.Scrollbar(tab,orient='vertical',command=canvas.yview)
        horizontal=ttk.Scrollbar(tab,orient='horizontal',command=canvas.xview)
        canvas.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
        canvas.grid(row=row,column=0,sticky='nsew')
        vertical.grid(row=row,column=1,sticky='ns')
        horizontal.grid(row=row+1,column=0,sticky='ew')
        body=ttk.Frame(canvas,padding=(0,0,6,6))
        window=canvas.create_window((0,0),window=body,anchor='nw')
        def resize(event=None):
            width=max(canvas.winfo_width(),body.winfo_reqwidth())
            if int(float(canvas.itemcget(window,'width')))!=width:
                canvas.itemconfigure(window,width=width)
            canvas.configure(scrollregion=(0,0,width,max(1,body.winfo_reqheight())))
        body.bind('<Configure>',resize)
        canvas.bind('<Configure>',resize)
        tab.scroll_canvas=canvas
        tab.refresh_scroll=resize
        return body

    def _queue_layout_refresh(self,event=None):
        # Maximize/restore can emit several Configure events. Wait for the
        # window manager to settle; never resize the root from this callback.
        if self.closing or (event is not None and event.widget not in (self,self.notebook)):return
        if self.layout_after is not None:self.after_cancel(self.layout_after)
        self.layout_after=self.after(100,self._refresh_layout)

    def _refresh_layout(self):
        self.layout_after=None
        if self.closing:return
        tab=self.nametowidget(self.notebook.select())
        refresh=getattr(tab,'refresh_scroll',None)
        if tab is self.live_tab:
            self._reflow_live_toolbar()
            self._resize_camera_preview()
        if refresh is not None:refresh()

    def _tab_wheel(self,event):
        """Scroll only the visible tab, not dropdowns or text-entry widgets."""
        if isinstance(event.widget,(ttk.Combobox,ttk.Entry,tk.Entry,tk.Text,ttk.Treeview)):
            return
        tab=self.nametowidget(self.notebook.select())
        canvas=getattr(tab,'scroll_canvas',None)
        if canvas is None:return
        widget=event.widget
        while widget is not None and widget is not tab:
            widget=getattr(widget,'master',None)
        if widget is not tab:return
        if getattr(event,'num',None)==4:steps=-1
        elif getattr(event,'num',None)==5:steps=1
        else:
            delta=getattr(event,'delta',0)
            if not delta:return
            steps=-int(delta/120) if abs(delta)>=120 else (-1 if delta>0 else 1)
        if event.state & 1:canvas.xview_scroll(steps,'units')
        else:canvas.yview_scroll(steps,'units')
        return 'break'

    def _build_live(self):
        """Focused live screen: fixed video, eye measurements, closure duration, alert."""
        root = self.live_body
        toolbar = ttk.Frame(self.live_fixed)
        toolbar.pack(fill='x', pady=(0, 4))
        self.live_toolbar=toolbar
        camera_group=ttk.Frame(toolbar)
        capture_group=ttk.Frame(toolbar)
        identity_group=ttk.Frame(toolbar)
        self.toolbar_groups=(camera_group,capture_group,identity_group)
        self.toolbar_layout=None
        ttk.Label(camera_group, text='Camera:').pack(side='left')
        self.camera_id = tk.StringVar(value='0')
        ttk.Entry(camera_group, textvariable=self.camera_id, width=4).pack(side='left', padx=(5, 12))
        self.start_btn = ttk.Button(camera_group, text='Start Camera', command=self._start_camera, style='Compact.TButton')
        self.start_btn.pack(side='left', padx=(0, 7))
        self.stop_btn = ttk.Button(camera_group, text='Stop Camera', command=self._stop_camera, state='disabled', style='Compact.TButton')
        self.stop_btn.pack(side='left')
        self.capture_buttons=[]
        for label in ('Open','Closed'):
            btn=ttk.Button(capture_group,text='Capture '+display_label(label).upper(),command=lambda l=label:self._capture_labelled(l),state='disabled',style='Compact.TButton')
            btn.pack(side='left',padx=(0,5))
            self.capture_buttons.append(btn)
        self.undo_btn=ttk.Button(capture_group,text='Undo last',command=self._undo_capture,state='disabled',style='Compact.TButton')
        self.undo_btn.pack(side='left')
        self.person_var=tk.StringVar(value='volunteer01')
        self.session_var=tk.StringVar(value=datetime.now().strftime('session_%Y%m%d'))
        self.identity_entries=[]
        for label,var,width in [('Subject:',self.person_var,12),('Session:',self.session_var,18)]:
            ttk.Label(identity_group,text=label).pack(side='left',padx=(0,3))
            entry=ttk.Entry(identity_group,textvariable=var,width=width)
            entry.pack(side='left',padx=(0,5))
            self.identity_entries.append(entry)
        self.operation_var=tk.StringVar(value='Ready')
        # Direct-child placement with explicit toolbar height prevents both
        # sibling-frame occlusion and shared-grid-column wrap problems.
        toolbar.configure(height=36)
        self.after_idle(self._reflow_live_toolbar)
        toolbar.bind('<Configure>',lambda event:self._reflow_live_toolbar(event.width),add='+')
        settings2=ttk.Frame(root);settings2.pack(fill='x',pady=(0,3))
        # Audio remains enabled by default; optional controls are in Testing.
        self.alarm_enabled = tk.BooleanVar(value=True)
        self.alarm_status_var=tk.StringVar(value='Audio: ready')
        self.warning_var = tk.StringVar(value='1.5')
        self.conf_var = tk.StringVar(value='0.80')
        ttk.Entry(settings2, textvariable=self.conf_var, width=6).pack(side='right', padx=(4,14))
        ttk.Label(settings2,text='CNN confidence:').pack(side='right')
        self.ear_threshold_var = tk.StringVar(value='0.20')
        ttk.Entry(settings2, textvariable=self.ear_threshold_var, width=6).pack(side='right', padx=(4, 14))
        ttk.Label(settings2, text='EAR threshold:').pack(side='right')
        ttk.Entry(settings2, textvariable=self.warning_var, width=6).pack(side='right', padx=(4, 14))
        ttk.Label(settings2, text='Warning (s):').pack(side='right')

        settings = ttk.Frame(root)
        settings.pack(fill='x', pady=(0, 6))
        ttk.Label(settings, text='Detection method:').pack(side='left')
        self.detection_var = tk.StringVar(value=METHODS[0])
        self.detection_combo = ttk.Combobox(settings, textvariable=self.detection_var,
                                             values=METHODS, state='readonly', width=34)
        self.detection_combo.pack(side='left', padx=(5, 12))
        self.blink_threshold_var = tk.StringVar(value='0.50')
        ttk.Label(settings, text='Google blink threshold:').pack(side='left')
        ttk.Entry(settings, textvariable=self.blink_threshold_var, width=6).pack(side='left', padx=5)
        ttk.Label(settings, text='Stop camera to change method.', style='Hint.TLabel').pack(side='left', padx=8)
        self.live_model_hint=tk.StringVar(value='No checkpoint needed')
        ttk.Label(root,textvariable=self.live_model_hint,style='Hint.TLabel',wraplength=850).pack(anchor='w',pady=(0,4))
        self.detection_combo.bind('<<ComboboxSelected>>',lambda e:self._update_live_model_hint())

        content = ttk.Frame(root)
        content.pack(fill='x', anchor='n')
        content.columnconfigure(0, weight=0)
        content.columnconfigure(1, weight=1)

        # Compact preview only; the camera and classifier still use original frames.
        left = ttk.LabelFrame(content, text='Live Webcam (compact preview)', padding=5)
        left.grid(row=0, column=0, sticky='nw', padx=(0, 8))
        self.preview_size=CAMERA_VIEW_SIZE
        # Canvas items never participate in the Tk geometry request. In particular,
        # incoming camera images cannot grow the preview or move pinned controls.
        self.preview_shell=ttk.Frame(left,width=self.preview_size[0],height=self.preview_size[1])
        self.preview_shell.grid(row=1,column=0,sticky='nw')
        self.preview_shell.grid_propagate(False)
        self.preview_shell.rowconfigure(0,weight=1)
        self.preview_shell.columnconfigure(0,weight=1)
        self.preview=tk.Canvas(self.preview_shell,width=1,height=1,bg='#1d2938',
                               bd=0,highlightthickness=0)
        self.preview.grid(row=0,column=0,sticky='nsew')
        self.camera_image_item=self.preview.create_image(0,0,anchor='nw')
        self.camera_text_item=self.preview.create_text(self.preview_size[0]//2,self.preview_size[1]//2,
            text='Start the camera to see eye tracking',fill='white',font=('Segoe UI',10),width=150)
        self.fps_label = tk.StringVar(value='Processing FPS: —')
        ttk.Label(left, textvariable=self.fps_label).grid(row=0, column=0, sticky='w', pady=(0, 3))

        right = ttk.Frame(content)
        right.grid(row=0, column=1, sticky='new')

        measurements = ttk.LabelFrame(right, text='Left / Right Eye Measurements', padding=6)
        measurements.pack(fill='x', pady=(0, 5))
        self.left_metric_var = tk.StringVar(value='EAR: —')
        self.right_metric_var = tk.StringVar(value='EAR: —')
        self.left_var = tk.StringVar(value='State: —')
        self.right_var = tk.StringVar(value='State: —')
        for i,(label, metric, state) in enumerate([
            ('LEFT EYE (on screen)', self.left_metric_var, self.left_var),
            ('RIGHT EYE (on screen)', self.right_metric_var, self.right_var),
        ]):
            measurements.columnconfigure(i,weight=1)
            block = ttk.Frame(measurements)
            block.grid(row=0,column=i,sticky='nw',padx=(0,4),pady=(0,3))
            ttk.Label(block, text=label, style='Hint.TLabel').pack(anchor='w')
            ttk.Label(block, textvariable=metric, style='Value.TLabel').pack(anchor='w', pady=(3, 0))
            ttk.Label(block, textvariable=state, wraplength=155).pack(anchor='w')

        monitor = ttk.LabelFrame(right, text='Eye Closure Monitor', padding=6)
        monitor.pack(fill='x', pady=(0, 5))
        self.duration_var = tk.StringVar(value='0.00 s')
        self.alert_var = tk.StringVar(value='Camera stopped')
        self.observation_var = tk.StringVar(value='Driver: —')
        self.method_var = tk.StringVar(value='Method: —')
        self.decision_detail_var = tk.StringVar(value='')
        ttk.Label(monitor, text='CONTINUOUS EYE CLOSURE', style='Hint.TLabel').pack(anchor='w')
        ttk.Label(monitor, textvariable=self.duration_var,
                  font=('Segoe UI Semibold', 20)).pack(anchor='w', pady=(3, 4))
        ttk.Label(monitor, textvariable=self.alert_var, style='Value.TLabel').pack(anchor='w')
        ttk.Label(monitor, textvariable=self.observation_var).pack(anchor='w', pady=(5, 0))
        ttk.Label(monitor, textvariable=self.method_var, style='Hint.TLabel',
                  wraplength=360).pack(anchor='w', pady=(2, 0))
        ttk.Label(monitor,textvariable=self.decision_detail_var,style='Hint.TLabel',wraplength=430).pack(anchor='w')

        # Persist the last observations in a separate visible panel, even with data collection hidden.
        self.saved_summary_var=tk.StringVar(value='No saved measurements yet.')
        summary=ttk.LabelFrame(self.live_fixed,text='Last saved measurements',padding=4)
        summary.pack(fill='x',pady=(0,4))
        self.saved_summary_panel=summary
        ttk.Label(summary,textvariable=self.saved_summary_var,style='Hint.TLabel',wraplength=850).pack(anchor='w')
        self._build_capture(self.live_fixed, right)
        self._build_live_menu()
        self._refresh_saved_summary()
        self.live_tab.scroll_canvas.bind('<Configure>',lambda e:self._queue_layout_refresh(),add='+')

        # Other alert defaults remain fixed to keep Live Monitoring uncluttered.
        self.caution_var = tk.StringVar(value='0.5')
        self.recovery_var = tk.StringVar(value='0.3')

    def _reflow_live_toolbar(self,width=None):
        """Keep toolbar groups in order; wrap whole groups on narrow windows."""
        if self.closing or not hasattr(self,'toolbar_groups'):return
        if width is None:width=self.live_toolbar.winfo_width()
        if width<=1:return
        x=y=0; row_height=0; positions=[]
        for group in self.toolbar_groups:
            w=group.winfo_reqwidth();h=group.winfo_reqheight()
            if x and x+w>width:
                y+=row_height+3;x=0;row_height=0
            positions.append((x,y,w,h))
            x+=w+7;row_height=max(row_height,h)
        height=y+row_height+2
        layout=(tuple(positions),height)
        if layout==self.toolbar_layout:return
        self.toolbar_layout=layout
        self.live_toolbar.configure(height=height)
        for group,(x,y,w,h) in zip(self.toolbar_groups,positions):
            group.place(x=x,y=y,width=w,height=h)

    def _resize_camera_preview(self):
        # Adjust the display only, not acquisition, eye crops, or inference.
        # Leave room for detection settings and FPS; on tiny windows scroll.
        if not hasattr(self,'preview'):return
        viewport=self.live_tab.scroll_canvas
        if viewport.winfo_height()<=1:return
        h=min(360,max(120,viewport.winfo_height()-122))
        w=min(480,max(160,(h*4)//3),max(160,viewport.winfo_width()-390))
        size=(w,(w*3)//4)
        if size==self.preview_size:return
        self.preview_size=size
        self.preview_shell.configure(width=size[0],height=size[1])
        self._paint_camera(self.current_frame if self.camera_active else None)

    def _paint_camera(self, frame=None, message='Camera stopped'):
        """Paint pixels into a canvas, never configure a widget to the source image size."""
        w,h=self.preview_size
        self.preview.coords(self.camera_text_item,w//2,h//2)
        self.preview.itemconfigure(self.camera_text_item,width=max(100,w-16))
        if frame is None:
            self.preview.itemconfigure(self.camera_image_item,image='')
            self.preview.itemconfigure(self.camera_text_item,text=message,state='normal')
            self.photos.pop('cam',None)
            return
        image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        image=ImageOps.contain(image,(w,h),method=Image.Resampling.BILINEAR)
        photo=ImageTk.PhotoImage(image,master=self)
        self.preview.coords(self.camera_image_item,(w-image.width)//2,(h-image.height)//2)
        self.preview.itemconfigure(self.camera_image_item,image=photo)
        self.preview.itemconfigure(self.camera_text_item,state='hidden')
        self.photos['cam']=photo

    def _build_capture(self, parent, preview_parent):
        # Keep all capture actions outside the scrolling camera area.
        box=ttk.LabelFrame(parent,text='Capture settings — consent / countdown',padding=4)
        self.capture_panel=box
        self.capture_visible=tk.BooleanVar(value=False)
        self.capture_consent=tk.BooleanVar(value=False)
        self.capture_delay=tk.BooleanVar(value=True)
        controls=ttk.Frame(box);controls.pack(fill='x')
        checks=ttk.Frame(controls);checks.grid(row=0,column=0,sticky='w')
        ttk.Checkbutton(checks,text='Participant consent confirmed',variable=self.capture_consent).pack(side='left',padx=(2,7))
        ttk.Checkbutton(checks,text='3-second countdown',variable=self.capture_delay).pack(side='left')
        self.capture_count_var=tk.StringVar(value='')
        self.capture_status=tk.StringVar(value='Start camera; A / S shortcuts outside input fields.')
        # Countdown and save confirmation remain visible even with settings hidden.
        notices=ttk.Frame(parent);notices.pack(fill='x',before=self.saved_summary_panel,pady=(0,3))
        ttk.Label(notices,textvariable=self.operation_var,style='TLabel').pack(side='left',padx=(0,12))
        ttk.Label(notices,textvariable=self.capture_count_var,style='Hint.TLabel').pack(side='left',padx=(0,12))
        ttk.Label(notices,textvariable=self.capture_status,style='Hint.TLabel',wraplength=500).pack(side='left')
        info=ttk.Frame(preview_parent);self.capture_preview_panel=info
        self.photos['blankcapture']=ImageTk.PhotoImage(Image.new('RGB',(208,44),'#e7edf3'))
        self.capture_preview=tk.Label(info,text='Last eye crops',image=self.photos['blankcapture'],compound='center',bg='#e7edf3',fg='#203245')
        self.capture_preview.pack(fill='x',pady=2)
        self.bind('<KeyPress-a>',lambda e:self._capture_shortcut(e,'Open'))
        self.bind('<KeyPress-s>',lambda e:self._capture_shortcut(e,'Closed'))
        self._refresh_capture_counts()

    def _build_live_menu(self):
        menu=tk.Menu(self);self.configure(menu=menu)
        collection=tk.Menu(menu,tearoff=False)
        collection.add_checkbutton(label='Show capture settings',variable=self.capture_visible,command=self._toggle_capture)
        menu.add_cascade(label='Data collection',menu=collection)
        testing=tk.Menu(menu,tearoff=False)
        testing.add_checkbutton(label='Sound warning',variable=self.alarm_enabled,command=self._alarm_setting_changed)
        testing.add_command(label='Test Alarm (2 s)',command=self._test_alarm)
        testing.add_command(label='Audio status',command=lambda:messagebox.showinfo('Audio status',self.alarm_status_var.get(),parent=self))
        testing.add_separator()
        testing.add_command(label='Saved Measurements',command=self._view_measurements)
        testing.add_command(label='Record current FPS sample',command=self._record_sample)
        testing.add_command(label='Open CSV folder',command=lambda:self._open_folder(OUTPUTS))
        menu.add_cascade(label='Testing',menu=testing)

    def _toggle_capture(self):
        if self.capture_visible.get():
            self.notebook.select(self.live_tab)
            self.capture_panel.pack(fill='x',pady=(0,5),before=self.saved_summary_panel)
            self.capture_preview_panel.pack(fill='x',pady=2)
        else:
            self.capture_panel.pack_forget()
            self.capture_preview_panel.pack_forget()
        self._capture_controls()
        self._queue_layout_refresh()

    def _capture_shortcut(self,event,label):
        if self.notebook.select()!=str(self.live_tab) or isinstance(event.widget,(tk.Entry,ttk.Entry,ttk.Combobox,tk.Text)):
            return
        if self.camera_active and self.capture_pending is None:
            self._capture_labelled(label)
        return 'break'

    def _refresh_capture_counts(self):
        totals={'Open':0,'Closed':0}
        for path in CAPTURED.rglob('*'):
            if path.is_file() and path.suffix.lower() in EXTENSIONS and path.parent.name.lower() in CLASS_ALIASES:
                totals[CLASS_ALIASES[path.parent.name.lower()]]+=1
        self.capture_count_var.set(f"Awake: {totals['Open']}   Sleepy: {totals['Closed']}   Total: {sum(totals.values())}")

    @staticmethod
    def _enable(widget, enabled):
        # Set the actual ttk state bit, rather than continually rewriting the
        # compatibility -state option on every 80 ms refresh.
        if widget.instate(('disabled',)) == enabled:
            widget.state(('!disabled',) if enabled else ('disabled',))

    def _sync_operation_controls(self):
        """One source of truth for operation locks; only update changed states."""
        other_busy=self.training or self.evaluating or self.preparing or self.closing
        busy=other_busy or self.camera_active
        stopping=bool(self.camera_active and self.camera and self.camera.stop_event.is_set())
        for widget in (self.start_btn,self.train_btn,self.evaluate_btn,self.split_btn):
            self._enable(widget,not busy)
        self._enable(self.stop_btn,self.camera_active and not stopping and not self.closing)
        self._enable(self.detection_combo,not (self.camera_active or self.closing))
        self._enable(self.model_combo,not (self.evaluating or self.closing))
        self._enable(self.train_stop_btn,self.training and not self.train_stop.is_set() and not self.closing)
        status=('Closing safely' if self.closing else 'Training running — see Training tab' if self.training else
                'Evaluation running — see Evaluation tab' if self.evaluating else 'Dataset preparation running' if self.preparing else
                'Camera stopping — releasing resources' if stopping else 'Camera active' if self.camera_active else 'Ready — click Start Camera')
        if self.operation_var.get()!=status:self.operation_var.set(status)
        self._capture_controls()

    def _capture_controls(self):
        enabled=bool(self.camera_active and self.capture_pending is None and not self.closing and not (self.camera and self.camera.stop_event.is_set()))
        for btn in self.capture_buttons:self._enable(btn,enabled)
        self._enable(self.undo_btn,bool(self.last_capture and self.capture_pending is None and not (self.training or self.evaluating or self.preparing or self.closing)))

    def _build_data(self):
        parent=self.data_tab
        heading=ttk.LabelFrame(parent,text='Dataset Sources');heading.pack(fill='x',pady=(0,10))
        actions=ttk.Frame(heading);actions.pack(fill='x',pady=3)
        ttk.Button(actions,text='Add Dataset Folder',command=self._add_folder).pack(side='left',padx=3)
        ttk.Button(actions,text='Add Captured Images',command=self._add_captured).pack(side='left',padx=3)
        ttk.Button(actions,text='Clear Sources',command=self._clear_sources).pack(side='left',padx=3)
        ttk.Button(actions,text='Open Cleaning Reports',command=lambda:self._open_folder(OUTPUTS)).pack(side='left',padx=3)
        ttk.Label(heading,text='Select the dataset parent containing Awake/Sleepy or train/test. Duplicate conflicts are excluded, never deleted.',style='Hint.TLabel',wraplength=950).pack(anchor='w')
        self.source_label=tk.StringVar(value='No dataset sources selected')
        ttk.Label(heading,textvariable=self.source_label,wraplength=850).pack(fill='x',pady=4)
        ttk.Label(parent,text='For optional webcam captures: Live Monitoring > Capture AWAKE / Capture SLEEPY. Then click Add Captured Images here.',style='Hint.TLabel').pack(anchor='w',pady=6)
        prep=ttk.LabelFrame(parent,text='Validate and Prepare Dataset');prep.pack(fill='x')
        self.split_mode=tk.StringVar(value='grouped')
        ttk.Radiobutton(prep,text='Subject-independent (recommended; rebuild 70/15/15 by participant)',variable=self.split_mode,value='grouped',command=self._mark_dataset_dirty).pack(anchor='w')
        ttk.Radiobutton(prep,text='Publisher train/test (preserve test; identity may be unknown)',variable=self.split_mode,value='publisher',command=self._mark_dataset_dirty).pack(anchor='w')
        row=ttk.Frame(prep);row.pack(fill='x')
        ttk.Label(row,text='Random seed').pack(side='left')
        self.seed_var=tk.StringVar(value='42')
        ttk.Entry(row,textvariable=self.seed_var,width=8).pack(side='left',padx=8)
        self.split_btn=ttk.Button(row,text='Validate and Prepare Train / Val / Test',command=self._prepare_dataset)
        self.split_btn.pack(side='left')
        self.dataset_summary=tk.StringVar(value='Select a dataset source. Both Awake (open eyes) and Sleepy (closed eyes) images are required in every split.')
        ttk.Label(prep,textvariable=self.dataset_summary,wraplength=950,justify='left').pack(anchor='w',pady=10)
        self.seed_trace=self.seed_var.trace_add('write',lambda *_:self._mark_dataset_dirty())
        ttk.Label(parent,text='Accepted: original MRL filename metadata OR <subject>/<session>/<Awake|Sleepy>/<image> (Open/Closed also accepted).\n'
                  'Publisher layout: train/Awake, train/Sleepy, test/Awake, test/Sleepy (val optional).\n'
                  'Processed / Unprocessed are containers, not eye-state labels. Select only one version of the same images.',style='Hint.TLabel').pack(anchor='w',pady=(8,0))

    def _build_train(self):
        root=self.train_tab
        config=ttk.LabelFrame(root,text='Transfer Learning Configuration');config.pack(fill='x',pady=(0,10))
        row=ttk.Frame(config);row.pack(fill='x',pady=3)
        self.mode_var=tk.StringVar(value='frozen')
        ttk.Label(row,text='Training method').pack(side='left',padx=4)
        ttk.Combobox(row,textvariable=self.mode_var,values=['frozen','finetune','yolo'],state='readonly',width=14).pack(side='left',padx=(4,20))
        self.epochs_var=tk.StringVar(value='15')
        self.batch_var=tk.StringVar(value='16')
        self.lr_var=tk.StringVar(value='0.001')
        for label,var,width in [('Max epochs',self.epochs_var,7),('Batch',self.batch_var,6),('Learning rate',self.lr_var,10)]:
            ttk.Label(row,text=label).pack(side='left',padx=4)
            ttk.Entry(row,textvariable=var,width=width).pack(side='left',padx=(4,12))
        row2=ttk.Frame(config);row2.pack(fill='x',pady=4)
        self.train_btn=ttk.Button(row2,text='Start Model Training',command=self._start_training)
        self.train_btn.pack(side='left',padx=3)
        self.train_stop_btn=ttk.Button(row2,text='Stop Training Safely',command=self._stop_training,state='disabled')
        self.train_stop_btn.pack(side='left',padx=3)
        ttk.Label(row2,text='ImageNet weights download on first use; yolo = YOLO11n frozen head training.',style='Hint.TLabel').pack(side='left',padx=12)
        progress=ttk.LabelFrame(root,text='Training Progress');progress.pack(fill='x',pady=(0,8))
        self.training_status=tk.StringVar(value='Idle — prepare data first')
        ttk.Label(progress,textvariable=self.training_status).pack(anchor='w')
        self.progress=ttk.Progressbar(progress,mode='determinate',maximum=100)
        self.progress.pack(fill='x',pady=6)
        self.training_metrics=tk.StringVar(value='Epoch: —   Train loss: —   Train accuracy: —   Validation loss: —   Validation accuracy: —')
        ttk.Label(progress,textvariable=self.training_metrics).pack(anchor='w')
        plots=ttk.LabelFrame(root,text='Live Accuracy and Loss Curves');plots.pack(fill='both',expand=True)
        plots.columnconfigure(0,weight=1);plots.columnconfigure(1,weight=1);plots.rowconfigure(0,weight=1)
        self.chart_acc=tk.Canvas(plots,bg='white',highlightthickness=1,highlightbackground='#d1dbe5',height=190)
        self.chart_acc.grid(row=0,column=0,sticky='nsew',padx=(0,7),pady=3)
        self.chart_loss=tk.Canvas(plots,bg='white',highlightthickness=1,highlightbackground='#d1dbe5',height=190)
        self.chart_loss.grid(row=0,column=1,sticky='nsew',padx=(7,0),pady=3)
        self._draw_charts()

    def _build_results(self):
        root=self.results_body
        modelbox=ttk.LabelFrame(root,text='Model Management — ResNet18 / YOLO11n');modelbox.pack(fill='x',pady=(0,8))
        line=ttk.Frame(modelbox);line.pack(fill='x')
        self.model_var=tk.StringVar(value=str(CHECKPOINT) if CHECKPOINT.is_file() else '')
        self.model_choice=tk.StringVar()
        self.model_combo=ttk.Combobox(line,textvariable=self.model_choice,state='readonly')
        self.model_combo.pack(side='left',fill='x',expand=True,padx=(0,8))
        self.model_combo.bind('<<ComboboxSelected>>',self._model_chosen)
        ttk.Button(line,text='Import .pt',command=self._select_model).pack(side='left',padx=3)
        ttk.Button(line,text='Refresh',command=self._refresh_models).pack(side='left')
        self.model_status=tk.StringVar(value='No trained model selected')
        ttk.Label(modelbox,textvariable=self.model_status,wraplength=950).pack(anchor='w',pady=3)
        ttk.Label(modelbox,text='Live Monitoring automatically selects its own matching checkpoint. This selection is for evaluation only.',style='Hint.TLabel').pack(anchor='w')
        self.compare_table=ttk.Treeview(modelbox,columns=('mode','validation','accuracy','recall','f1'),show='headings',height=3)
        for key,title,width in [('mode','Method',210),('validation','Best validation accuracy',180),('accuracy','Test accuracy',120),('recall','Sleepy recall',120),('f1','Macro F1',120)]:
            self.compare_table.heading(key,text=title);self.compare_table.column(key,width=width,anchor='center')
        self.compare_table.pack(fill='x',pady=5)
        self.compare_table.bind('<<TreeviewSelect>>',self._comparison_chosen)
        self.comparison_paths={}
        ttk.Label(modelbox,text='Click a trained model row or choose it in the dropdown. Both select the same checkpoint.',style='Hint.TLabel').pack(anchor='w')
        ttk.Label(modelbox,text='Compare on the same manifests. * Older saved result: checkpoint identity not fingerprinted; re-evaluate to verify.',style='Hint.TLabel').pack(anchor='w')
        line2=ttk.Frame(root);line2.pack(fill='x',pady=5)
        self.evaluate_btn=ttk.Button(line2,text='Evaluate Selected Model',command=self._start_evaluation)
        self.evaluate_btn.pack(side='left',padx=(0,8))
        ttk.Button(line2,text='Open Outputs Folder',command=lambda:self._open_folder(OUTPUTS)).pack(side='left')
        self.matrix_open_btn=ttk.Button(line2,text='Open Full Confusion Matrix',command=self._open_matrix,state='disabled')
        self.matrix_open_btn.pack(side='left',padx=(8,0))
        self.eval_status=tk.StringVar(value='No evaluation performed. Prepare split, train model, then test.')
        ttk.Label(root,textvariable=self.eval_status,wraplength=980).pack(anchor='w',pady=6)
        stats=ttk.LabelFrame(root,text='Measured Test Metrics');stats.pack(fill='x',pady=(4,8))
        self.test_stats=tk.StringVar(value='Accuracy: —   Sleepy precision: —   Sleepy recall: —   Macro F1: —   Inference FPS: —')
        ttk.Label(stats,textvariable=self.test_stats,wraplength=950).pack(anchor='w',pady=5)
        matrix=ttk.LabelFrame(root,text='Confusion Matrix — held-out test images');matrix.pack(fill='x')
        self.matrix_label=tk.Label(matrix,text='Evaluate a trained model to generate confusion matrix',bg='#f5f7f9',fg='#516274')
        self.matrix_label.pack(fill='x',pady=4)
        ttk.Label(matrix,text='Scroll down to see the complete plot, or open the full-size PNG above.',style='Hint.TLabel').pack(anchor='w')

    def _build_footer(self):
        # Minimal status line; full timestamped events are retained in outputs/events.log.
        footer = ttk.Frame(self, padding=(16, 5, 16, 7))
        footer.grid(row=2,column=0,sticky='ew')
        self.status_line = tk.StringVar(value='Ready')
        ttk.Label(footer, textvariable=self.status_line, style='Hint.TLabel').pack(anchor='w')
        self.log_area = tk.Text(self, height=1, state='disabled')  # Internal log buffer; hidden.
        self._log(f'{GUI_BUILD} | Running {Path(__file__).resolve()}')

    def _log(self,message):
        line=f'[{datetime.now().strftime("%H:%M:%S")}] {message}'
        if not hasattr(self,'log_area'):
            self.log_entries.append(line);return
        self.log_area.config(state='normal')
        self.log_area.insert('end',line+'\n');self.log_area.see('end')
        self.log_area.config(state='disabled')
        self.log_entries.append(line)
        self.status_line.set(message[:150])
        logpath=OUTPUTS/'events.log'
        with logpath.open('a',encoding='utf-8') as f:f.write(line+'\n')

    def _values(self):
        cam = int(self.camera_id.get())
        confidence = float(self.conf_var.get())
        caution = float(self.caution_var.get())
        warning = float(self.warning_var.get())
        recovery = float(self.recovery_var.get())
        ear_threshold = float(self.ear_threshold_var.get())
        blink_threshold = float(self.blink_threshold_var.get())
        if not 0 < blink_threshold < 1:
            raise ValueError('Google blink threshold must be between 0 and 1.')
        if (not 0 <= cam <= 20 or not 0.5 <= confidence <= 1.0
                or not 0 < caution < warning <= 30 or not 0 <= recovery <= 10
                or not 0.05 <= ear_threshold <= 0.50):
            raise ValueError('Camera 0–20, warning above 0.5 and up to 30 seconds, '
                             'EAR threshold 0.05–0.50.')
        return cam, confidence, caution, warning, recovery, ear_threshold, blink_threshold

    def _start_camera(self):
        if self.camera_active or self.training or self.evaluating or self.preparing:return
        try:
            cam,conf,caution,warning,recovery,ear_threshold,blink_threshold=self._values()
        except ValueError as e:
            messagebox.showerror('Invalid settings',str(e));return
        method=self.detection_var.get()
        try:
            ckpt=select_live_checkpoint(method,self.model_options,MODELS,self.model_var.get())
        except ValueError:
            self._refresh_models()
            try:ckpt=select_live_checkpoint(method,self.model_options,MODELS,self.model_var.get())
            except ValueError as exc:
                messagebox.showerror('Checkpoint missing',str(exc),parent=self);return
        self._update_live_model_hint()
        self._drain_warnings()
        self.events=Queue(maxsize=12)
        self.warning_events=Queue()
        self.live_run_id=uuid4().hex
        self.live_checkpoint=ckpt
        self.live_snapshot=None
        self.alarm_condition=False
        self.last_frame_at=0
        self._cancel_alarm()
        self.active_warning_seconds=warning
        try:
            self.camera=CameraWorker(cam,self.events,ckpt or None,conf,caution,warning,recovery,ear_threshold,
                                     method=method,blink_threshold=blink_threshold,warning_events=self.warning_events)
            self.camera.daemon=False
            self.camera_active=True
            self._sync_operation_controls()
            self._paint_camera(message='Starting camera…')
            self._log(f'Starting local webcam — {method} | {Path(ckpt).name if ckpt else "no checkpoint"} | CNN confidence {conf:.0%}')
            self.workers=[t for t in self.workers if t.is_alive()]
            self.camera.start()
            self.workers.append(self.camera)
        except Exception as exc:
            self._camera_finished()
            self._log(f'Camera startup failed: {type(exc).__name__}: {exc}')
            messagebox.showerror('Camera startup failed',str(exc),parent=self)

    def _stop_camera(self):
        if self.camera:self.camera.stop_event.set()
        self.alarm_condition=False
        self._cancel_alarm()
        if self.capture_after is not None:
            self.after_cancel(self.capture_after);self.capture_after=None
        self.capture_pending=None
        self.last_frame_at=0
        self._sync_operation_controls()
        self._log('Camera stop requested.')

    def _display_frame(self, msg):
        self.current_frame = msg['frame']
        self.current_eyes = msg['eyes']
        self.last_frame_at = msg.get('captured_at',time.monotonic())
        self.live_snapshot=snapshot(msg,self.active_warning_seconds,self.live_checkpoint,self.live_run_id)
        self._paint_camera(msg['frame'])
        self.fps_label.set(f"Processing FPS: {msg['fps']:.1f}")
        use_cnn = msg['model_loaded']
        method = msg.get('method', METHODS[2] if use_cnn else METHODS[1])
        blink = msg.get('blink', {})
        google_states = msg.get('google_states', {})
        ear = msg.get('ear', {})
        estimated = msg.get('estimated', {})
        predictions = msg['pred']
        for key, metric_var, state_var in [
            ('Screen-left', self.left_metric_var, self.left_var),
            ('Screen-right', self.right_metric_var, self.right_var),
        ]:
            measured = ear.get(key)
            metric_var.set(f'EAR: {measured:.3f}' if measured is not None else 'EAR: —')
            if method == METHODS[0]:
                score = blink.get(key)
                metric_var.set(f'Blink: {score:.3f}' if score is not None else 'Blink: —')
                state = google_states.get(key)
                state_var.set(f'Google: {state} eye' if state else 'Google: Unavailable')
            elif use_cnn:
                state = predictions.get(key)
                state_var.set(f'{"YOLO11n" if method==METHODS[4] else "ResNet18"}: {display_label(state[0])} ({state[0].lower()}) {state[1]*100:.1f}%'  if state else
                              'Classifier: Unavailable')
            else:
                state = estimated.get(key)
                state_var.set(f'EAR: {display_label(state)} ({state.lower()} eyes)' if state else 'EAR estimate: Unavailable')
        self.duration_var.set(f"{msg['duration']:.2f} s")
        # Driver status is a heuristic, not a diagnosis. Brief blinks are not sleepy.
        observation = msg['observation']
        if observation == 'Closed':
            driver_state = ('Sleepy (prolonged closure)' if msg['duration'] >= self.active_warning_seconds
                            else 'Eyes closed (monitoring)')
        elif observation == 'Open':
            driver_state = 'Awake (estimate)'
        else:
            driver_state = 'Uncertain'
        self.alarm_condition = observation == 'Closed' and msg['duration'] >= self.active_warning_seconds
        self.alert_var.set(msg['status'])
        self.observation_var.set(f'Driver: {driver_state}')
        self.method_var.set(f'Method: {method} + elapsed time')
        self.decision_detail_var.set(msg.get('decision_detail',''))

    def _test_alarm(self):
        """Explicit, two-second audio test; does not create a drowsiness event."""
        if self.closing:return
        if not self.alarm_enabled.get():
            self.alarm_status_var.set('Audio: muted — enable Sound warning first')
            return
        self.alarm_test_until=time.monotonic()+2.0
        self._log('Manual audio test requested (2 seconds).')
        self._sync_alarm()

    def _alarm_setting_changed(self):
        if not self.alarm_enabled.get():self._cancel_alarm()
        self._sync_alarm()

    def _cancel_alarm(self):
        self.alarm_test_until=0.0
        self.alarm_notice_until=0.0
        self._stop_alarm_audio()

    def _stop_alarm_audio(self):
        if self.alarm_backend=='wav':
            try:
                import winsound
                winsound.PlaySound(None,0)
            except Exception as exc:
                self._log(f'Audio stop error: {exc}')
        self.alarm_backend=None
        self.alarm_next_bell=0.0

    def _sync_alarm(self):
        """Main-thread audio control; never block camera processing or Tk."""
        now=time.monotonic()
        testing=now<self.alarm_test_until
        active=(self.camera_active and not (self.camera and self.camera.stop_event.is_set()))
        ongoing=(self.alarm_condition and self.last_frame_at>0 and now-self.last_frame_at<=1.0)
        live=active and (ongoing or now<self.alarm_notice_until)
        if self.closing or not self.alarm_enabled.get() or not (testing or live):
            if self.alarm_backend:self._stop_alarm_audio()
            self.alarm_status_var.set('Audio: muted' if not self.alarm_enabled.get() else 'Audio: ready')
            return
        if self.alarm_backend is None:
            if sys.platform.startswith('win'):
                try:
                    import winsound
                    if not ALARM_WAV.is_file():raise FileNotFoundError(str(ALARM_WAV))
                    winsound.PlaySound(str(ALARM_WAV),winsound.SND_FILENAME|winsound.SND_ASYNC|winsound.SND_LOOP|winsound.SND_NODEFAULT)
                    self.alarm_backend='wav'
                    self._log('Audio: repeating WAV playback requested.')
                except Exception as exc:
                    self._log(f'WAV playback failed: {exc}; using system bell fallback.')
            if self.alarm_backend is None:self.alarm_backend='bell'
        if self.alarm_backend=='bell' and now>=self.alarm_next_bell:
            self.bell()
            self.alarm_next_bell=now+0.8
        mode='WARNING' if live else 'TEST'
        backend='WAV' if self.alarm_backend=='wav' else 'system bell fallback'
        self.alarm_status_var.set(f'Audio: {mode} — {backend} requested')

    def _capture_labelled(self,label):
        if self.capture_pending is not None or not self.camera_active or (self.camera and self.camera.stop_event.is_set()):return
        if not self.capture_consent.get():
            self.capture_visible.set(True);self._toggle_capture()
            messagebox.showwarning('Consent required','Confirm participant consent in Capture settings, then click the desired capture button again.');return
        if len(self.current_eyes)!=2 or time.monotonic()-self.last_frame_at>1.0:
            messagebox.showwarning('Eye crops missing','Keep both eyes visible in the live camera.');return
        subject=self.person_var.get().strip().lower();session=self.session_var.get().strip()
        if not subject or not session or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in subject+session):
            messagebox.showerror('Invalid ID','Use non-empty subject/session IDs with letters, digits, dash, underscore only.');return
        token=object();self.capture_pending=token
        self._capture_controls()
        def tick(remaining):
            self.capture_after=None
            if self.closing or self.capture_pending is not token:return
            if not self.camera_active or (self.camera and self.camera.stop_event.is_set()):
                self.capture_pending=None;self._capture_controls();return
            if remaining:
                self.capture_status.set(f'Keep eyes {label.upper()} — capturing in {remaining} s')
                self.capture_after=self.after(1000,lambda:tick(remaining-1));return
            self.capture_pending=None;self._capture_controls()
            if not self.capture_consent.get() or len(self.current_eyes)!=2 or time.monotonic()-self.last_frame_at>1.0:
                self.capture_status.set('Capture cancelled: consent or fresh eye crops unavailable.');return
            folder=CAPTURED/subject/session/display_label(label)
            paths=[]
            try:
                folder.mkdir(parents=True,exist_ok=True)
                stem=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                for key,img in self.current_eyes.items():
                    path=folder/f"{stem}_{key.lower().replace('-','_')}.png"
                    paths.append(path)
                    if not cv2.imwrite(str(path),img):raise OSError(f'Cannot save {path}')
            except Exception as exc:
                for path in paths:path.unlink(missing_ok=True)
                self.capture_status.set(f'Capture failed: {exc}');return
            self.last_capture=paths
            self.last_capture_id=stem+'_'+uuid4().hex[:8]
            row=dict(self.live_snapshot or {},event='capture',record_id=self.last_capture_id,
                     manual_label=display_label(label),subject=subject,session=session,
                     image_files=';'.join(str(p) for p in paths))
            saved=self._save_measurement(row)
            thumbs=[]
            for key in ('Screen-left','Screen-right'):
                eye=Image.fromarray(cv2.cvtColor(self.current_eyes[key],cv2.COLOR_BGR2RGB))
                thumbs.append(ImageOps.contain(eye,(100,40)))
            preview=Image.new('RGB',(208,44),'#1d2938')
            for i,eye in enumerate(thumbs):preview.paste(eye,(i*104+(104-eye.width)//2,(44-eye.height)//2))
            photo=ImageTk.PhotoImage(preview);self.photos['capture']=photo
            self.capture_preview.configure(image=photo,text='')
            self.capture_status.set(f'Saved 2 {display_label(label)} crops. '+('Measurements saved; verify preview.' if saved else 'Measurement CSV failed; see status.'))
            self._refresh_capture_counts();self._capture_controls()
            if CAPTURED.resolve() in self.dataset_sources:self._mark_dataset_dirty()
            self._log(f'Captured 2 manually labeled {display_label(label)} ({label}) eye crops, subject={subject}, session={session}.')
        tick(3 if self.capture_delay.get() else 0)

    def _undo_capture(self):
        if not self.last_capture or self.training or self.evaluating or self.preparing:return
        if not messagebox.askyesno('Undo capture','Delete the last two captured eye images?'):return
        try:
            for path in self.last_capture:path.unlink(missing_ok=True)
        except OSError as exc:
            messagebox.showerror('Delete failed',str(exc));return
        if self.last_capture_id:
            self._save_measurement(dict(event='capture_undo',record_id=self.last_capture_id))
        self.last_capture_id=''
        self.last_capture=[];self.capture_preview.configure(image=self.photos['blankcapture'],text='Last eye crops')
        self.photos.pop('capture',None);self._refresh_capture_counts();self._capture_controls()
        self.capture_status.set('Last capture removed.');self._mark_dataset_dirty()

    def _save_measurement(self,row):
        try:
            if self.live_log is None:raise OSError(self.live_log_error or 'CSV unavailable')
            self.live_log.add(row)
        except (OSError,ValueError) as exc:
            self.live_log_error=str(exc)
            self._refresh_saved_summary()
            self._log(f'Live measurement could not be saved: {exc}')
            return False
        self.live_log_error=''
        self._refresh_saved_summary()
        return True

    def _refresh_saved_summary(self):
        if not hasattr(self,'saved_summary_var'):return
        if self.live_log_error:
            self.saved_summary_var.set('Measurement CSV error: '+self.live_log_error[:120]);return
        cap=self.live_log.last('capture') if self.live_log else None
        warn=self.live_log.last('warning') if self.live_log else None
        parts=[]
        if cap:parts.append(f"Last capture: {cap.get('manual_label')} | {number(cap,'closure_s')} s | {number(cap,'fps',1)} FPS")
        if warn:parts.append(f"Last warning ({warn.get('method') or 'unknown method'}): {number(warn,'closure_s')} s | delay {number(warn,'internal_delay_s',3)} s | {number(warn,'fps',1)} FPS")
        self.saved_summary_var.set('\n'.join(parts) or 'No saved measurements yet.')

    def _record_sample(self):
        if (not self.camera_active or not self.live_snapshot or time.monotonic()-self.last_frame_at>1.0
                or (self.camera and self.camera.stop_event.is_set())):
            messagebox.showinfo('Live sample','Start the camera and wait for a fresh frame.');return
        if self._save_measurement(dict(self.live_snapshot,event='sample',record_id=uuid4().hex)):
            self._log('Live sample saved to live_measurements.csv.')

    def _view_measurements(self):
        win=tk.Toplevel(self);win.title('Saved live measurements — Assignment 3')
        win.geometry(f'{min(850,self.winfo_screenwidth()-60)}x{min(530,self.winfo_screenheight()-100)}')
        win.columnconfigure(0,weight=1);win.rowconfigure(1,weight=1)
        bar=ttk.Frame(win,padding=8);bar.grid(row=0,column=0,sticky='ew')
        body=ttk.Frame(win,padding=8);body.grid(row=1,column=0,sticky='nsew')
        body.columnconfigure(0,weight=1);body.rowconfigure(0,weight=1)
        text=tk.Text(body,wrap='word',font=('Segoe UI',10),height=12)
        text.grid(row=0,column=0,sticky='nsew')
        scroll=ttk.Scrollbar(body,command=text.yview);scroll.grid(row=0,column=1,sticky='ns');text.configure(yscrollcommand=scroll.set)
        def refresh():
            text.configure(state='normal');text.delete('1.0','end')
            for title,kind in [('LAST CAPTURE (manual label)','capture'),('LAST WARNING EVENT','warning'),('LAST MANUAL FPS SAMPLE','sample')]:
                text.insert('end',title+'\n'+describe(self.live_log.last(kind) if self.live_log else None)+'\n\n')
            if self.live_log_error:text.insert('end','CSV error: '+self.live_log_error+'\n')
            text.configure(state='disabled')
        ttk.Button(bar,text='Refresh',command=refresh).pack(side='left')
        ttk.Button(bar,text='Record current FPS sample',command=lambda:(self._record_sample(),refresh())).pack(side='left',padx=5)
        ttk.Button(bar,text='Open CSV folder',command=lambda:self._open_folder(OUTPUTS)).pack(side='left')
        ttk.Button(bar,text='Close',command=win.destroy).pack(side='right')
        ttk.Label(win,text='Saved locally in outputs/live_measurements.csv. Warning events do not confirm audible playback.',wraplength=650,padding=8).grid(row=2,column=0,sticky='w')
        refresh()

    def _add_folder(self):
        folder=filedialog.askdirectory(title='Select original MRL or grouped Awake/Sleepy (or Open/Closed) dataset folder')
        if not folder:return
        selected=Path(folder)
        suggested=selected
        if selected.name.lower() in CLASS_ALIASES:
            suggested=selected.parent
        if suggested.name.lower() in ('train','training','test','testing','val','validation','valid'):
            parent=suggested.parent
            names={p.name.lower() for p in parent.iterdir() if p.is_dir()}
            if names & {'train','training'} and names & {'test','testing'}:
                suggested=parent
        if suggested!=selected and messagebox.askyesno('Include complete dataset?',
                f'You selected a class or split folder. Include its dataset parent to find other classes/splits?\n\n{suggested}\n\nChoose No to keep only the selected folder.'):
            selected=suggested
        self._add_source(selected)

    def _add_captured(self):
        self._add_source(CAPTURED)

    def _add_source(self,folder):
        if self.preparing or self.training or self.evaluating:return
        folder=Path(folder).resolve()
        if folder not in self.dataset_sources:
            self.dataset_sources.append(folder);self._mark_dataset_dirty()
        self.source_label.set(' | '.join(str(p) for p in self.dataset_sources))
        self._log(f'Dataset source selected: {folder}')

    def _clear_sources(self):
        if self.preparing or self.training or self.evaluating:return
        self.dataset_sources.clear();self.source_label.set('No dataset sources selected');self._mark_dataset_dirty()

    def _mark_dataset_dirty(self):
        self.dataset_dirty=True
        self.dataset_summary.set('Dataset selection changed. Validate and prepare again before training/evaluation.')

    def _prepare_dataset(self):
        if self.training or self.evaluating or self.camera_active or self.preparing:
            messagebox.showwarning('Busy','Stop camera, training or evaluation before preparing data.');return
        if not self.dataset_sources:
            messagebox.showwarning('Dataset missing','Add a dataset source first.');return
        try: seed=int(self.seed_var.get())
        except ValueError:
            messagebox.showerror('Invalid seed','Use an integer seed.');return
        mode=self.split_mode.get()
        if mode=='publisher' and not messagebox.askyesno('Publisher split limitation','Publisher test images stay in the test partition, except exact duplicates excluded during cleaning. If subject IDs are missing, participant independence cannot be guaranteed. Continue?'):return
        self.preparing=True;self.dataset_dirty=True;self._sync_operation_controls()
        sources=list(self.dataset_sources)
        self.dataset_summary.set('Scanning image labels and checking duplicates...')
        self.dataset_thread=threading.Thread(target=prepare_worker,
            args=(self.jobs,sources,seed,mode),name='A3_DatasetPrep',daemon=False)
        self.workers=[t for t in self.workers if t.is_alive()]
        self.workers.append(self.dataset_thread)
        self.dataset_thread.start()

    def _data_ready(self):
        if self.dataset_dirty:
            messagebox.showwarning('Dataset changed','Validate and prepare your dataset again first.');return False
        try:manifest_signature()
        except Exception as exc:messagebox.showwarning('Dataset missing',str(exc));return False
        return True

    def _start_training(self):
        if self.camera_active or self.training or self.evaluating or self.preparing:
            messagebox.showwarning('Busy','Stop camera or other experiments first.');return
        if not self._data_ready():return
        try:
            mode=self.mode_var.get()
            epochs=int(self.epochs_var.get());batch=int(self.batch_var.get());lr=float(self.lr_var.get())
            if not 1<=epochs<=100 or not 1<=batch<=256 or not 0<lr<=.1:raise ValueError()
        except ValueError:
            messagebox.showerror('Invalid settings','Epochs 1–100, batch 1–256, learning rate >0 and <=0.1.');return
        self.training=True;self.train_stop.clear();self.history=[];self._sync_operation_controls();self._draw_charts()
        self.progress['value']=0
        self.training_status.set(f'Training classifier ({mode}), please monitor log...')
        self.training_thread=threading.Thread(target=train_worker,
            args=(self.jobs,mode,epochs,batch,lr,self.train_stop),name='A3_ResNetTrain',daemon=False)
        self.workers=[t for t in self.workers if t.is_alive()]
        self.workers.append(self.training_thread)
        self.training_thread.start()
        self._log(f'Started {mode} transfer-learning experiment. Epochs={epochs}, batch={batch}, LR={lr}')

    def _stop_training(self):
        self.train_stop.set();self._sync_operation_controls()
        self._log('Stop requested. Waiting until current batch finishes.')

    def _draw_charts(self):
        for canvas,metric,title in [(self.chart_acc,'accuracy','Accuracy'),(self.chart_loss,'loss','Loss')]:
            canvas.delete('all')
            w=max(280,canvas.winfo_width());h=max(160,canvas.winfo_height())
            canvas.create_text(12,10,text=title,anchor='w',fill='#1f3146',font=('Segoe UI',11,'bold'))
            x0,y0,x1,y1=42,30,w-12,h-28
            canvas.create_line(x0,y0,x0,y1,x1,y1,fill='#7890a5')
            if len(self.history)<2:
                canvas.create_text((x0+x1)//2,(y0+y1)//2,text='Waiting for epoch results',fill='#8390a1')
                continue
            series1=[float(e[f'train_{metric}']) for e in self.history]
            series2=[float(e[f'val_{metric}']) for e in self.history]
            max_value=1.0 if metric=='accuracy' else max(0.1,max(series1+series2)*1.15)
            epochs=[e['epoch'] for e in self.history]
            def points(values):
                return [((x0+(x1-x0)*(i/max(1,len(values)-1))),
                         (y1-(y1-y0)*v/max_value)) for i,v in enumerate(values)]
            for values,color in [(series1,'#2563eb'),(series2,'#0f766e')]:
                coords=[c for point in points(values) for c in point]
                canvas.create_line(*coords,fill=color,width=2,smooth=True)
            canvas.create_text(x0,y1+12,text='Epoch '+str(epochs[0]),anchor='w',font=('Segoe UI',8))
            canvas.create_text(x1,y1+12,text=str(epochs[-1]),anchor='e',font=('Segoe UI',8))
            canvas.create_text(w-70,12,text='Train / Val',fill='#4c6074',font=('Segoe UI',8))

    def _update_live_model_hint(self):
        if not hasattr(self,'live_model_hint'):return
        try:
            path=select_live_checkpoint(self.detection_var.get(),self.model_options,MODELS,self.model_var.get())
            self.live_model_hint.set('Live checkpoint: '+Path(path).name if path else 'No checkpoint needed')
        except ValueError as exc:self.live_model_hint.set(str(exc))

    def _refresh_models(self):
        if self.training or self.evaluating:return
        import torch
        paths=set(MODELS.glob('*.pt')) | self.imported_models
        selected=self.model_var.get()
        if selected:paths.add(Path(selected))
        self.model_options={'No classifier checkpoint selected':('',{})}
        for path in sorted(paths):
            if not path.is_file():continue
            try:
                ckpt=torch.load(str(path),map_location='cpu',weights_only=True)
                if ckpt.get('architecture') not in ('resnet18','yolo11n-cls') or tuple(ckpt.get('classes',()))!=('Closed','Open') or (ckpt.get('architecture')=='yolo11n-cls')!=(ckpt.get('mode')=='yolo'):
                    raise ValueError('Not a compatible project classifier checkpoint')
                meta={k:ckpt.get(k) for k in ('mode','epoch','val_accuracy','manifest_signature','architecture')}
                del ckpt
                self.model_options[f'{path.name} — {path.parent}']=(str(path.resolve()),meta)
            except Exception as exc:self._log(f'Cannot use {path.name}: {exc}')
        self.model_combo['values']=list(self.model_options)
        matches=[name for name,(path,_) in self.model_options.items() if path and selected and Path(path)==Path(selected).resolve()]
        if not matches and not hasattr(self,'models_initialized'):
            matches=[name for name,(path,_) in self.model_options.items() if path]
        self.models_initialized=True
        self.model_choice.set(matches[0] if matches else next(iter(self.model_options)))
        self._model_chosen()

    def _model_chosen(self,event=None,refresh=True):
        path,meta=self.model_options.get(self.model_choice.get(),('',{}))
        previous=self.model_var.get()
        self.model_var.set(path)
        if previous!=path:
            self.test_stats.set('Accuracy: —   Sleepy precision: —   Sleepy recall: —   Macro F1: —   Inference FPS: —')
            self._clear_matrix('No matching saved confusion matrix for the selected checkpoint.')
            self.eval_status.set('Selected checkpoint changed. See comparison table for saved metrics.')
        if path:
            val=meta.get('val_accuracy');score=f'{val:.1%}' if isinstance(val,(int,float)) else 'unknown'
            self.model_status.set(f"Selected: {Path(path).name} | {meta.get('mode')} | epoch {meta.get('epoch')} | validation accuracy {score}")
        else:self.model_status.set('No classifier checkpoint — Google/EAR can run without one.')
        self.evaluate_btn.configure(text='Evaluate '+Path(path).name if path else 'Evaluate Selected Model')
        if refresh:self._refresh_comparison()
        self._load_selected_report()
        self._update_live_model_hint()

    def _comparison_chosen(self,event=None):
        selection=self.compare_table.selection()
        path=self.comparison_paths.get(selection[0],'') if selection else ''
        current=self.model_var.get()
        if self.evaluating or self.training or self.camera_active or self.preparing or not path:
            # An unavailable row or a busy operation cannot change the target.
            if path!=current:
                matching=[i for i,p in self.comparison_paths.items() if p and p==current]
                if matching and tuple(self.compare_table.selection())!=tuple(matching):
                    self.compare_table.selection_set(matching[0])
                elif not matching and selection:
                    self.compare_table.selection_remove(*selection)
            return
        if path==current:return
        name=next((name for name,(p,_) in self.model_options.items() if p==path),None)
        if name is not None:
            self.model_choice.set(name)
            self._model_chosen(refresh=False)

    def _refresh_comparison(self):
        for item in self.compare_table.get_children():self.compare_table.delete(item)
        self.comparison_paths={}
        self.saved_comparison={}
        try:signature=manifest_signature()
        except Exception:signature=None
        for mode,title in [('frozen','Frozen ResNet18'),('finetune','Fine-tuned ResNet18'),('yolo','YOLO11n (frozen)')]:
            candidates=[(p,m) for p,m in self.model_options.values() if m.get('mode')==mode]
            selected=self.model_var.get()
            default=next(((p,m) for p,m in candidates if Path(p).name==('yolo11n_cls_best.pt' if mode=='yolo' else f'resnet18_{mode}_best.pt')),candidates[0] if candidates else ('',{}))
            path,meta=next(((p,m) for p,m in candidates if p==selected),default)
            value=meta.get('val_accuracy');val=f'{value:.1%}' if isinstance(value,(float,int)) else 'Not trained' if not path else 'Unknown'
            comparable=bool(signature and meta.get('manifest_signature')==signature)
            if path and not comparable:val+=' (unverified split)'
            met,legacy=find_saved_metrics(OUTPUTS,path,signature) if comparable else (None,False)
            if met:
                self.saved_comparison[path]=(met,legacy)
                values=[f"{met[k]:.1%}"+(' *' if legacy else '') for k in METRIC_KEYS]
            else:
                values=['Not evaluated' if comparable else '—','—','—']
            item=self.compare_table.insert('', 'end',iid=mode,values=(title,val,*values))
            self.comparison_paths[item]=path
        selected=self.model_var.get()
        matching=[i for i,p in self.comparison_paths.items() if p and p==selected]
        if matching:self.compare_table.selection_set(matching[0])

    def _select_model(self):
        if self.training or self.evaluating:return
        path=filedialog.askopenfilename(title='Choose trusted project classifier checkpoint',filetypes=[('PyTorch checkpoint','*.pt'),('All files','*.*')])
        if path:
            self.imported_models.add(Path(path));self.model_var.set(path);self._refresh_models()

    def _start_evaluation(self):
        if self.evaluating or self.camera_active or self.training or self.preparing:
            messagebox.showwarning('Busy','Stop the camera or training before evaluating.');return
        if not self._data_ready():return
        model=self.model_var.get().strip()
        if not model or not Path(model).is_file():
            messagebox.showerror('Checkpoint missing','Train a model or select an existing .pt file.');return
        meta=self.model_options.get(self.model_choice.get(),('',{}))[1]
        if not meta.get('manifest_signature') and not messagebox.askyesno('Legacy checkpoint','Training split provenance is unavailable. Evaluation cannot certify an independent test. Continue for exploratory results only?'):return
        self.evaluating=True;self._sync_operation_controls()
        self.evaluating_model_name=Path(model).name
        self.eval_status.set(f'Evaluating {self.evaluating_model_name} on untouched test images...')
        self._log(f'Started evaluation: {model}')
        self.eval_thread=threading.Thread(target=eval_worker,
            args=(self.jobs,model),name='A3_Evaluation',daemon=False)
        self.workers=[t for t in self.workers if t.is_alive()]
        self.workers.append(self.eval_thread)
        self.eval_thread.start()

    def _clear_matrix(self,text):
        self.matrix_path=None
        self.matrix_open_btn.configure(state='disabled')
        self.matrix_label.configure(image='',text=text)
        self.photos.pop('matrix',None)

    def _show_confusion_image(self,path):
        path=Path(path)
        if not path.is_file():
            self._clear_matrix('Saved confusion matrix PNG not found. Check Outputs Folder.')
            return
        try:
            with Image.open(path) as img:
                image=img.convert('RGB')
                image.thumbnail((700,430),Image.Resampling.LANCZOS)
                photo=ImageTk.PhotoImage(image,master=self)
        except (OSError,ValueError):
            self._clear_matrix('Unable to read the confusion matrix PNG.')
            return
        self.matrix_label.configure(image=photo,text='')
        self.photos['matrix']=photo
        self.matrix_path=path
        self.matrix_open_btn.configure(state='normal')

    def _load_selected_report(self):
        """Restore the matching report's metrics AND matrix without new inference."""
        if self.evaluating:return
        path=self.model_var.get()
        saved=self.saved_comparison.get(path)
        if not saved:
            self.test_stats.set('Accuracy: —   Sleepy precision: —   Sleepy recall: —   Macro F1: —   Inference FPS: —')
            self._clear_matrix('No matching saved confusion matrix. Evaluate the selected checkpoint if needed.')
            self.eval_status.set('No matching saved result for the selected checkpoint.' if path else 'No classifier checkpoint selected.')
            return
        met,legacy=saved
        def percent(key):
            value=met.get(key)
            return f'{value:.1%}' if isinstance(value,(float,int)) else '—'
        speed=met.get('cnn_images_per_second')
        fps=f'{speed:.1f}' if isinstance(speed,(float,int)) else '—'
        self.test_stats.set(f"Accuracy {percent('accuracy')}   Sleepy precision {percent('closed_precision')}   "
                            f"Sleepy recall {percent('closed_recall')}   Macro F1 {percent('macro_f1')}   CNN FPS (batched) {fps}")
        report=Path(met['_report_path'])
        self.eval_status.set(('Saved result (legacy checkpoint identity *)' if legacy else 'Saved result')+': '+Path(path).name+' | '+str(report.parent))
        self._show_confusion_image(report.parent/'confusion_matrix.png')

    def _open_matrix(self):
        path=self.matrix_path
        if path is None or not path.is_file():
            messagebox.showinfo('Confusion matrix','No saved matrix for the selected model.');return
        try:
            if sys.platform.startswith('win'):os.startfile(str(path))
            else:
                import subprocess
                subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(path)])
        except OSError as exc:
            messagebox.showerror('Open confusion matrix',str(exc))

    def _open_folder(self,path):
        path=Path(path)
        path.mkdir(parents=True,exist_ok=True)
        if sys.platform.startswith('win'):
            os.startfile(str(path))
        elif sys.platform=='darwin':
            import subprocess;subprocess.Popen(['open',str(path)])
        else:
            import subprocess;subprocess.Popen(['xdg-open',str(path)])

    def _drain_warnings(self):
        try:
            while True:
                event=self.warning_events.get_nowait()
                # A confirmed, fresh warning must be audible even if the newest frame
                # has already become uncertain/open before the GUI polls it.
                now=time.monotonic()
                if (self.camera_active and not self.closing and self.alarm_enabled.get()
                        and not (self.camera and self.camera.stop_event.is_set())
                        and 0 <= now-event.get('warning_at',now) <= 2.0):
                    self.alarm_notice_until=max(self.alarm_notice_until,now+1.0)
                    self._sync_alarm()
                row=snapshot(event,self.active_warning_seconds,self.live_checkpoint,self.live_run_id)
                row.update(event='warning',record_id=uuid4().hex,internal_delay_s=float(event['duration'])-self.active_warning_seconds)
                self._save_measurement(row)
                self._log('WARNING event: '+event['message']+f" ({event['duration']:.2f}s)")
        except Empty:pass

    def _camera_finished(self):
        self.camera_active=False
        self.camera=None
        self.alarm_condition=False
        self._cancel_alarm()
        if self.capture_after is not None:
            self.after_cancel(self.capture_after);self.capture_after=None
        self.capture_pending=None;self.last_frame_at=0
        self.current_frame=None;self.current_eyes={};self.live_snapshot=None
        self._sync_operation_controls()
        self._paint_camera(message='Camera stopped')
        self.fps_label.set('Processing FPS: —')
        self.alert_var.set('Camera stopped');self.observation_var.set('Driver: —')
        self.duration_var.set('0.00 s')
        self.left_metric_var.set('EAR: —');self.right_metric_var.set('EAR: —')
        self.left_var.set('State: —');self.right_var.set('State: —')
        self.method_var.set('Method: —')
        self.decision_detail_var.set('')
        self._log('Webcam worker ended. Camera resources released.')

    def _reconcile_workers(self):
        """Recover if a terminal message is lost. Never unlock a live worker."""
        if self.camera_active and (self.camera is None or not self.camera.is_alive()) and self.events.empty():
            self._camera_finished()
        if self.jobs.empty():
            for flag,thread_attr,status_attr in (
                ('training','training_thread','training_status'),
                ('evaluating','eval_thread','eval_status'),
                ('preparing','dataset_thread','dataset_summary'),
            ):
                worker=getattr(self,thread_attr)
                if getattr(self,flag) and worker is not None and not worker.is_alive():
                    setattr(self,flag,False)
                    if flag=='preparing':self.dataset_dirty=True
                    message=f'{flag.capitalize()} worker exited without a completion report; check saved outputs and events.log.'
                    getattr(self,status_attr).set(message)
                    self._log(message)

    def _poll(self):
        self.poll_after=None
        if self.closing:return
        try:
            self._poll_messages()
        except Exception:
            self._report_poll_error('GUI message processing')
        finally:
            if not self.closing:
                try:
                    self._reconcile_workers()
                    self._sync_operation_controls()
                    self._sync_alarm()
                except Exception:
                    self._report_poll_error('GUI control refresh')
                finally:
                    if not self.closing:self.poll_after=self.after(80,self._poll)

    def _report_poll_error(self,context):
        detail=traceback.format_exc()
        print(context+' error: '+detail,file=sys.stderr)
        try:self._log(context+' error — see console / events.log. '+detail)
        except Exception:pass

    def _poll_messages(self):
        latest_frame=None; statuses=[]
        try:
            while True:
                msg=self.events.get_nowait()
                if msg['kind']=='frame':latest_frame=msg
                else:statuses.append(msg)
        except Empty:pass
        if latest_frame is not None and self.camera_active:
            self._display_frame(latest_frame)
        self._drain_warnings()
        for msg in statuses:
            kind=msg['kind']
            if kind=='error':
                self._log(msg['message']);messagebox.showerror('Camera error',msg['message'])
            elif kind=='alarm':
                self._log('WARNING event: '+msg['message']+f" ({msg['duration']:.2f}s)")
                # CameraWorker normally sends warnings through the dedicated queue.
            elif kind=='ended':
                # Worker may still be finishing its final Python instructions.
                # Reconciliation below unlocks only after it has actually exited.
                if self.camera is not None:self.camera.stop_event.set()
            else:self._log(msg.get('message',kind))
        try:
            while True:self._handle_job(self.jobs.get_nowait())
        except Empty:pass

    def _handle_job(self,msg):
        kind=msg['kind']
        if kind=='log':self._log(msg['message'])
        elif kind=='epoch':
            data=msg['data'];self.history.append(data)
            self.training_status.set(f"Epoch {data['epoch']} / {msg['epochs']}  |  checkpoint: {Path(msg['checkpoint']).name}")
            self.progress['value']=100*data['epoch']/msg['epochs']
            self.training_metrics.set(f"Epoch {data['epoch']}   Train loss {data['train_loss']:.3f}   Train acc {data['train_accuracy']:.1%}   "
                                      f"Val loss {data['val_loss']:.3f}   Val acc {data['val_accuracy']:.1%}")
            self._draw_charts()
        elif kind in ('training_done','training_error'):
            self.training=False;self._sync_operation_controls()
            if kind=='training_done':
                data=msg['data'];self.model_var.set(data['checkpoint']);self.model_metrics={k:v for k,v in self.model_metrics.items() if k[0]!=str(Path(data['checkpoint']).resolve())};self._refresh_models()
                self.training_status.set('Completed. Best model saved; selected in Evaluation tab.')
                self._log(f"Training finished. Best val accuracy: {data['best_val_accuracy']:.1%}; results {data['results_dir']}")
            else:
                self.training_status.set('Training failed — check error')
                self._log(msg['message']);messagebox.showerror('Training failure',msg['message'])
        elif kind in ('dataset_ready','dataset_error'):
            self.preparing=False;self._sync_operation_controls()
            if kind=='dataset_ready':
                self.dataset_dirty=(str(msg['seed'])!=self.seed_var.get().strip() or msg['mode']!=self.split_mode.get());self._refresh_comparison()
                if self.dataset_dirty:msg['message']+='\nSettings changed during preparation: prepare again.'
                self.dataset_summary.set(msg['message']);self._log('Prepared splits: '+msg['message'])
            else:
                self.dataset_summary.set('Dataset error: '+msg['message']);self._log(msg['message'])
                messagebox.showerror('Dataset preparation',msg['message'])
        elif kind=='eval_progress':
            eta=int(msg['eta']); done=msg['done']; total=msg['total']
            self.eval_status.set(f'Evaluating {self.evaluating_model_name}: {done:,}/{total:,} ({done/total:.1%}) | ETA {eta//60}m {eta%60}s')
        elif kind in ('eval_done','eval_error'):
            self.evaluating=False;self._sync_operation_controls()
            if kind=='eval_done':
                data=msg['data'];met=data['metrics']
                if met.get('manifest_verified'):
                    self.model_metrics[(str(Path(met['checkpoint']).resolve()),met['manifest_signature'])]=met
                self._refresh_comparison()
                self.test_stats.set(f"Accuracy {met['accuracy']:.1%}   Sleepy precision {met['closed_precision']:.1%}   "
                                    f"Sleepy recall {met['closed_recall']:.1%}   Macro F1 {met['macro_f1']:.1%}   "
                                    f"CNN FPS (batched) {met['cnn_images_per_second']:.1f}")
                self.eval_status.set(('Completed: ' if met.get('manifest_verified') else 'Exploratory (split provenance unknown): ')+Path(met['checkpoint']).name+' | '+data['results_dir'])
                self._show_confusion_image(Path(data['results_dir'])/'confusion_matrix.png')
                self._log(f"Evaluation finished on {met['test_images']} held-out eye images.")
            else:
                self.eval_status.set('Evaluation error. See log.');self._log(msg['message'])
                messagebox.showerror('Evaluation failure',msg['message'])

    def _request_stop(self):
        self.closing=True
        self._cancel_alarm()
        self.capture_pending=None
        self.train_stop.set()
        if self.camera:self.camera.stop_event.set()
        for attr in ('poll_after','capture_after','layout_after'):
            callback=getattr(self,attr,None)
            if callback is not None:
                self.after_cancel(callback)
                setattr(self,attr,None)

    def _close(self):
        if self.closing:return
        if self.training and not messagebox.askyesno('Training running','Stop training and close after the current batch finishes?'):
            return
        self._request_stop()
        self.status_line.set('Closing safely — finishing background work...')
        self._finish_close()

    def _finish_close(self):
        # Never destroy Tcl while a worker is still running. Keep GUI responsive.
        if any(t.is_alive() for t in self.workers):
            self.after(100,self._finish_close)
            return
        self._release_gui()

    def _release_gui(self):
        # Called only from the Tk main thread, after workers have stopped.
        for t in self.workers:t.join()
        self.workers.clear()
        self._drain_warnings()
        self.seed_var.trace_remove('write',self.seed_trace)
        self.photos.clear()
        self.destroy()


def main():
    # Reclaim any old Tk objects on the main thread before starting workers.
    gc.collect()
    app=Application()
    try:
        app.mainloop()
    finally:
        # Also handle an interrupted mainloop (e.g. Ctrl+C).
        try:
            exists=app.winfo_exists()
        except tk.TclError:
            exists=False
        if exists:
            app._request_stop()
            for t in app.workers:t.join()
            app._release_gui()
        del app
        gc.collect()


if __name__=='__main__':
    main()
