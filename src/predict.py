"""SIGNVISION 3000: Tkinter dashboard, CNN recognition and offline autocomplete."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import argparse
import json
import time
import threading
import queue
import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from PIL import Image, ImageTk
from common import (BASE_DIR, MODEL_PATH, LABELS_PATH, IMAGE_SIZE, CAMERA_INDEX,
                    PREPROCESS_VERSION, CONFIDENCE_THRESHOLD, hand_crop, model_input)
from suggestions import Composer, Suggestions

BG='#060b19'; PANEL='#101c32'; EDGE='#245674'; CYAN='#28e5fa'; GREEN='#4affac'
GOLD='#ffcf57'; PURPLE='#a78bfa'; RED='#ff607d'; TEXT='#eaf5ff'; MUTED='#91a9c7'
COOLDOWN=.65
STABLE_FRAMES=3
RELEASE_FRAMES=3

class Speech:
    """One engine, one worker; never run simultaneous speech loops."""
    def __init__(self):
        self.jobs=queue.Queue(); self.errors=queue.Queue(); self.enabled=False
        self.thread=threading.Thread(target=self._run,daemon=True); self.thread.start()
    def _run(self):
        try:
            import pyttsx3
            engine=pyttsx3.init()
            engine.setProperty('rate',150); engine.setProperty('volume',1.0)
        except Exception as exc:
            self.errors.put(str(exc)); return
        while True:
            job=self.jobs.get()
            if job is None: break
            text, forced=job
            if not self.enabled and not forced: continue
            try:
                engine.say(text); engine.runAndWait()
            except Exception as exc: self.errors.put(str(exc))
        try: engine.stop()
        except Exception: pass
    def say(self,text,forced=False):
        if text and (self.enabled or forced): self.jobs.put((text,forced))
    def clear(self):
        while True:
            try: self.jobs.get_nowait()
            except queue.Empty: break
    def close(self):
        self.enabled=False; self.clear(); self.jobs.put(None)

class App:
    def __init__(self,root,model,labels,camera):
        self.root=root; self.model=model; self.labels=labels; self.camera=camera
        self.composer=Composer(); self.sugg=Suggestions(BASE_DIR/'words.txt')
        self.speech=Speech(); self.cap=None; self.hands=None; self.running=False
        self.job=None; self.closed=False; self.photo=None; self.last=''; self.candidate=''
        self.streak=0; self.missing=0; self.last_time=0; self.prev=0; self.fps=0
        root.title('SIGNVISION 3000 | Real-time sign language recognition')
        sw,sh=root.winfo_screenwidth(),root.winfo_screenheight()
        root.geometry(f'{min(1240,sw-40)}x{min(780,sh-85)}')
        root.minsize(850,620); root.configure(bg=BG)
        self.build()
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<KeyPress>',self.key)
        root.after(150,root.focus_set)
        self.refresh_text(); self.start()

    def label(self,parent,text='',fg=TEXT,size=12,bold=False,bg=PANEL,**kw):
        return tk.Label(parent,text=text,fg=fg,bg=bg,font=('Segoe UI',size,'bold' if bold else 'normal'),**kw)
    def button(self,parent,text,command,color=CYAN,**kw):
        return tk.Button(parent,text=text,command=command,bg=color,fg=BG,
                         activebackground=TEXT,activeforeground=BG,disabledforeground=MUTED,
                         font=('Segoe UI',10,'bold'),relief='flat',bd=0,cursor='hand2',pady=7,**kw)
    def card(self,parent):
        return tk.Frame(parent,bg=PANEL,highlightbackground=EDGE,highlightthickness=1)
    def build(self):
        header=tk.Frame(self.root,bg=BG); header.pack(fill='x',padx=20,pady=(13,8))
        self.label(header,'SIGNVISION 3000',CYAN,24,True,BG).pack(side='left')
        self.label(header,'CNN  /  MEDIAPIPE  /  OFFLINE',GREEN,10,True,BG).pack(side='right')
        tk.Frame(self.root,bg=CYAN,height=2).pack(fill='x',padx=20)
        body=tk.Frame(self.root,bg=BG); body.pack(fill='both',expand=True,padx=20,pady=12)
        body.columnconfigure(0,weight=3); body.columnconfigure(1,weight=2,minsize=330); body.rowconfigure(0,weight=1)
        left=self.card(body); left.grid(row=0,column=0,sticky='nsew',padx=(0,10))
        self.label(left,'01  /  LIVE CAMERA',CYAN,13,True).pack(anchor='w',padx=12,pady=8)
        self.video=tk.Canvas(left,bg='#030712',highlightthickness=1,highlightbackground=CYAN,width=480,height=320)
        self.video.pack(fill='both',expand=True,padx=12,pady=(0,10))
        self.video.bind('<Configure>',lambda e: self.placeholder() if not self.running else None)
        self.status=self.label(left,'CAMERA OFF',RED,12,True); self.status.pack(anchor='w',padx=12)
        stats=tk.Frame(left,bg=PANEL); stats.pack(fill='x',padx=12,pady=(7,12))
        self.fps_label=self.label(stats,'FPS  --',CYAN,12,True); self.fps_label.pack(side='left')
        self.hand_label=self.label(stats,'HANDS  0',GREEN,12,True); self.hand_label.pack(side='left',padx=16)
        self.conf_label=self.label(stats,'CONF  --',GOLD,12,True); self.conf_label.pack(side='right')
        right=self.card(body); right.grid(row=0,column=1,sticky='nsew')
        self.label(right,'02  /  COMMUNICATION',PURPLE,13,True).pack(anchor='w',padx=13,pady=(9,4))
        self.pred=self.label(right,'Detected: --',GREEN,15,True); self.pred.pack(anchor='w',padx=13)
        self.label(right,'CURRENT WORD',CYAN,10,True).pack(anchor='w',padx=13,pady=(8,2))
        self.word=self.label(right,'_',TEXT,18,True,bg='#081325',anchor='w',padx=8)
        self.word.pack(fill='x',padx=13)
        self.label(right,'SENTENCE',GOLD,10,True).pack(anchor='w',padx=13,pady=(8,2))
        self.output=tk.Text(right,height=3,wrap='word',bg='#081325',fg=TEXT,relief='flat',font=('Segoe UI',13),padx=8,pady=6,highlightthickness=1,highlightbackground=EDGE,takefocus=0)
        self.output.pack(fill='x',padx=13); self.output.configure(state='disabled')
        self.label(right,'SUGGESTIONS',PURPLE,10,True).pack(anchor='w',padx=13,pady=(8,2))
        self.suggestion_buttons=[]
        grid=tk.Frame(right,bg=PANEL); grid.pack(fill='x',padx=13)
        for i in range(4):
            grid.columnconfigure(i%2,weight=1)
            b=self.button(grid,'--',lambda n=i:self.choose(n),PURPLE,wraplength=145)
            b.grid(row=i//2,column=i%2,sticky='ew',padx=2,pady=2); self.suggestion_buttons.append(b)
        self.label(right,'Click a suggestion or use F1–F4.',MUTED,9).pack(anchor='w',padx=13)
        actions=tk.Frame(right,bg=PANEL); actions.pack(fill='x',padx=13,pady=(8,4))
        for i,(name,cmd,color) in enumerate([('SPACE',self.commit,CYAN),('DELETE',self.delete,GOLD),('CLEAR (C)',self.clear,RED),('READ (R)',self.read,GREEN)]):
            actions.columnconfigure(i%2,weight=1)
            self.button(actions,name,cmd,color).grid(row=i//2,column=i%2,sticky='ew',padx=2,pady=2)
        self.voice_btn=self.button(right,'VOICE OFF (V)',self.toggle_voice,CYAN); self.voice_btn.pack(fill='x',padx=15,pady=3)
        self.voice_note=self.label(right,'Voice is optional; words are spoken when committed.',MUTED,9,wraplength=300,justify='left'); self.voice_note.pack(anchor='w',padx=13)
        controls=tk.Frame(self.root,bg=BG); controls.pack(fill='x',padx=20,pady=(0,12))
        self.button(controls,'START CAMERA (S)',self.start,GREEN).pack(side='left',padx=(0,7))
        self.button(controls,'STOP CAMERA (X)',self.stop,GOLD).pack(side='left')
        self.label(controls,'Release hand to repeat a letter  •  Space: finish word',MUTED,10,bg=BG).pack(side='left',padx=12)
        self.button(controls,'EXIT (Q)',self.close,RED).pack(side='right')
    def placeholder(self):
        self.video.delete('all'); self.video.create_text(self.video.winfo_width()/2,self.video.winfo_height()/2,text='CAMERA STANDBY',fill=CYAN,font=('Consolas',18,'bold'))
    def refresh_text(self):
        self.word.config(text=self.composer.buffer or '_')
        self.output.configure(state='normal'); self.output.delete('1.0','end'); self.output.insert('1.0',self.composer.text); self.output.see('end'); self.output.configure(state='disabled')
        self.choices=self.sugg.get(self.composer.buffer,self.composer.words)
        for i,b in enumerate(self.suggestion_buttons):
            text=self.choices[i] if i<len(self.choices) else ''
            b.config(text=text or '--',state='normal' if text else 'disabled')
    def commit(self):
        self.speech.say(self.composer.commit()); self.refresh_text()
    def choose(self,i):
        if i<len(self.choices): self.speech.say(self.composer.choose(self.choices[i])); self.refresh_text()
    def delete(self): self.composer.backspace(); self.refresh_text()
    def clear(self): self.composer.clear(); self.speech.clear(); self.refresh_text()
    def read(self): self.speech.say(self.composer.text,forced=True)
    def toggle_voice(self):
        self.speech.enabled=not self.speech.enabled
        if not self.speech.enabled: self.speech.clear()
        self.voice_btn.config(text=f'VOICE {"ON" if self.speech.enabled else "OFF"} (V)',bg=GREEN if self.speech.enabled else CYAN)
    def key(self,e):
        k=e.keysym.lower()
        actions={'q':self.close,'escape':self.close,'c':self.clear,'v':self.toggle_voice,'space':self.commit,'return':self.commit,'backspace':self.delete,'delete':self.delete,'r':self.read,'s':self.start,'x':self.stop}
        if k in actions: actions[k](); return 'break'
        if k in ('f1','f2','f3','f4'): self.choose(int(k[1:])-1); return 'break'
    def start(self):
        if self.running or self.closed: return
        cap=cv2.VideoCapture(self.camera)
        if not cap.isOpened():
            cap.release(); self.status.config(text='CAMERA UNAVAILABLE',fg=RED); return
        try: self.hands=mp.solutions.hands.Hands(max_num_hands=2,min_detection_confidence=.7,min_tracking_confidence=.6)
        except Exception as exc:
            cap.release(); messagebox.showerror('Hand tracker',str(exc),parent=self.root); return
        self.cap=cap; self.running=True; self.prev=0; self.last=''; self.candidate=''; self.streak=0; self.missing=0; self.last_time=0
        self.update()
    def stop(self):
        self.running=False
        if self.job is not None:
            self.root.after_cancel(self.job); self.job=None
        if self.cap is not None: self.cap.release(); self.cap=None
        if self.hands is not None: self.hands.close(); self.hands=None
        self.placeholder(); self.status.config(text='CAMERA OFF',fg=RED); self.pred.config(text='Detected: --'); self.fps_label.config(text='FPS  --'); self.hand_label.config(text='HANDS  0'); self.conf_label.config(text='CONF  --')
    def close(self):
        if self.closed: return
        self.closed=True; self.stop(); self.speech.close(); self.root.destroy()
    def update(self):
        self.job=None
        if not self.running: return
        try:
            ok,frame=self.cap.read()
            if not ok: self.stop(); self.status.config(text='CAMERA READ FAILED',fg=RED); return
            frame=cv2.flip(frame,1)
            result=self.hands.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            found=result.multi_hand_landmarks or []
            gray,box=hand_crop(frame,found)
            now=time.monotonic()
            if self.prev:
                instant=1/max(now-self.prev,.00001); self.fps=instant if not self.fps else .8*self.fps+.2*instant
            self.prev=now
            self.fps_label.config(text=f'FPS  {self.fps:.1f}'); self.hand_label.config(text=f'HANDS  {len(found)}')
            self.status.config(text='HAND TRACKING ACTIVE' if found else 'NO HAND DETECTED',fg=GREEN if found else RED)
            if gray is not None:
                self.missing=0
                probs=np.asarray(self.model(model_input(gray),training=False))[0]
                idx=int(probs.argmax()); conf=float(probs[idx]); label=self.labels[idx]
                self.pred.config(text=f'Detected: {label}',fg=GREEN if conf>CONFIDENCE_THRESHOLD else MUTED)
                self.conf_label.config(text=f'CONF  {conf:.0%}')
                if conf>CONFIDENCE_THRESHOLD:
                    if label==self.candidate: self.streak+=1
                    else: self.candidate=label; self.streak=1
                    if self.streak>=STABLE_FRAMES and label!=self.last and now-self.last_time>=COOLDOWN:
                        self.last=label; self.last_time=now
                        self.speech.say(self.composer.gesture(label)); self.refresh_text()
                else: self.candidate=''; self.streak=0
                if box:
                    x,y,x2,y2=box
                    cv2.rectangle(frame,(x,y),(x2,y2),(250,229,40),2)
                    cv2.putText(frame,f'{label} {conf:.0%}',(x,max(22,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.7,(172,255,74),2)
            else:
                self.missing+=1; self.candidate=''; self.streak=0
                if self.missing>=RELEASE_FRAMES: self.last=''
                self.pred.config(text='Detected: --',fg=MUTED); self.conf_label.config(text='CONF  --')
            for hand in found:
                mp.solutions.drawing_utils.draw_landmarks(frame,hand,mp.solutions.hands.HAND_CONNECTIONS,
                    mp.solutions.drawing_utils.DrawingSpec(color=(250,229,40),thickness=2,circle_radius=2),
                    mp.solutions.drawing_utils.DrawingSpec(color=(172,255,74),thickness=2))
            image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            w,h=max(1,self.video.winfo_width()),max(1,self.video.winfo_height())
            image.thumbnail((w,h),Image.Resampling.BILINEAR); self.photo=ImageTk.PhotoImage(image)
            self.video.delete('all'); self.video.create_image(w//2,h//2,image=self.photo)
            try:
                error=self.speech.errors.get_nowait(); self.voice_note.config(text='Speech error: '+error,fg=RED)
            except queue.Empty: pass
        except Exception as exc:
            self.stop(); messagebox.showerror('Prediction error',str(exc),parent=self.root); return
        self.job=self.root.after(10,self.update)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--camera',type=int,default=CAMERA_INDEX); args=parser.parse_args()
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file(): raise SystemExit('Train the model first: python src/train.py')
    meta=json.loads(LABELS_PATH.read_text(encoding='utf-8')); labels=meta['labels']
    if meta.get('image_size')!=IMAGE_SIZE or meta.get('preprocessing')!=PREPROCESS_VERSION: raise SystemExit('Model preprocessing mismatch. Recollect data and train again.')
    model=tf.keras.models.load_model(str(MODEL_PATH),compile=False)
    if model.output_shape[-1]!=len(labels): raise SystemExit('Model/label mismatch. Retrain before predicting.')
    root=tk.Tk(); app=App(root,model,labels,args.camera); root.mainloop()

if __name__=='__main__': main()
