"""Local CSV audit of capture snapshots, warning events and manual FPS samples"""
import csv
from datetime import datetime
from pathlib import Path

FIELDS = ('timestamp','event','record_id','run_id','method','checkpoint','subject','session',
          'manual_label','observation','status','warning_threshold_s','closure_s','internal_delay_s','fps',
          'left_ear','right_ear','left_blink','right_blink','left_prediction','right_prediction',
          'left_confidence','right_confidence','left_state','right_state','image_files')

def timestamp():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')

def snapshot(msg, threshold, checkpoint='', run_id=''):
    row = dict(timestamp=msg.get('timestamp') or timestamp(),run_id=run_id,method=msg.get('method',''),
               checkpoint=Path(checkpoint).name if checkpoint else '',observation=msg.get('observation',''),
               status=msg.get('status',''),warning_threshold_s=threshold,closure_s=msg.get('duration',''),fps=msg.get('fps',''))
    for side,key in [('left','Screen-left'),('right','Screen-right')]:
        for metric in ('ear','blink'):
            row[side+'_'+metric]=msg.get(metric,{}).get(key,'')
        pred=msg.get('pred',{}).get(key)
        if pred is not None:
            row[side+'_prediction'],row[side+'_confidence']=pred
        row[side+'_state']=msg.get('google_states',{}).get(key,msg.get('estimated',{}).get(key,'')) if pred is None else pred[0]
    return row

class MeasurementLog:
    def __init__(self, path):
        self.path=Path(path)
        self.rows=[]
        if self.path.exists():
            with self.path.open(newline='',encoding='utf-8-sig') as f:
                reader=csv.DictReader(f)
                if tuple(reader.fieldnames or ())!=FIELDS:raise ValueError('Unexpected live measurements CSV header')
                self.rows=list(reader)
    def add(self, row):
        row={k:row.get(k,'') for k in FIELDS}
        row['timestamp']=row['timestamp'] or timestamp()
        self.path.parent.mkdir(parents=True,exist_ok=True)
        header=not self.path.exists() or self.path.stat().st_size==0
        with self.path.open('a',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            if header:writer.writeheader()
            writer.writerow(row)
        self.rows.append(row)
    def last(self, event):
        undone={r['record_id'] for r in self.rows if r['event']=='capture_undo'}
        return next((r for r in reversed(self.rows) if r['event']==event and not (event=='capture' and r['record_id'] in undone)),None)

def number(row,key,places=2):
    try:return f'{float(row[key]):.{places}f}'
    except (KeyError,ValueError,TypeError):return '—'

def describe(row):
    if not row:return 'No saved measurement yet.'
    lines=[f"Time: {row.get('timestamp','')}",f"Method: {row.get('method','')} | Checkpoint: {row.get('checkpoint') or 'not required'}",
           f"Observation: {row.get('observation','')} | Status: {row.get('status','')}",
           f"Closure: {number(row,'closure_s')} s | Threshold: {number(row,'warning_threshold_s')} s | FPS: {number(row,'fps',1)}"]
    if row.get('event')=='warning':lines.append(f"Internal delay beyond threshold: {number(row,'internal_delay_s',3)} s (not physical audio latency)")
    if row.get('event')=='capture':lines.append(f"Manual label: {row.get('manual_label','')} | Subject: {row.get('subject','')} | Session: {row.get('session','')}")
    for side in ('left','right'):
        lines.append(f"{side.title()}: EAR {number(row,side+'_ear',3)} | Blink {number(row,side+'_blink',3)} | Class {row.get(side+'_prediction') or row.get(side+'_state') or '—'} | CNN confidence {number(row,side+'_confidence',3)}")
    return '\n'.join(lines)
