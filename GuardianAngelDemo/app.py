import base64
from datetime import datetime
from pathlib import Path
import cv2,numpy as np
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
app=FastAPI();prev=None
med=[["Morning · Tue AM","08:05","Pending"],["Midday · Wed AM","10:20","Pending"],["Evening · Tue PM","18:00","Pending"]]
ev=[{"time":datetime.now().strftime("%H:%M:%S"),"title":"Demo ready","detail":"Local session started. No video saved or sent.","kind":"info"}]
prompt="Hello. I’m here to help. When you’re ready, show the pill box to the camera.";last=None
class Frame(BaseModel): image:str
class Action(BaseModel): action:str
def state():return {"schedule":[{"label":x[0],"time":x[1],"status":x[2]} for x in med],"events":ev[-12:][::-1],"prompt":prompt,"last_seen":last}
def log(t,d,k="info"):ev.append({"time":datetime.now().strftime("%H:%M:%S"),"title":t,"detail":d,"kind":k})
@app.get("/",response_class=HTMLResponse)
def home():return Path(__file__).parent.joinpath("static/index.html").read_text(encoding="utf-8")
@app.get("/api/state")
def get_state():return state()
@app.post("/api/frame")
def analyze(f:Frame):
 global prev
 try:
  im=cv2.imdecode(np.frombuffer(base64.b64decode(f.image.split(",",1)[-1]),np.uint8),cv2.IMREAD_COLOR);im=cv2.resize(im,(480,270));g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(11,11),0);boxes=[];motion=0.
  if prev is not None:
   m=cv2.absdiff(prev,g);_,m=cv2.threshold(m,24,255,cv2.THRESH_BINARY);m=cv2.dilate(m,None,iterations=2);motion=cv2.countNonZero(m)/m.size
   cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
   for c in sorted(cs,key=cv2.contourArea,reverse=True):
    area=cv2.contourArea(c)
    if area<240:continue
    x,y,w,h=cv2.boundingRect(c);boxes.append({"x":x/480,"y":y/270,"w":w/480,"h":h/270,"score":min(.99,.50+area/18000)})
    if len(boxes)>=8:break
  prev=g;return {"boxes":boxes,"motion":round(motion,4)}
 except Exception as e:raise HTTPException(400,str(e))
@app.post("/api/demo")
def cue(a:Action):
 global prompt,last
 k=a.action
 if k=="verify":med[0][2]="Taken";prompt="Thank you. I’ve noted that the morning compartment was opened. Please follow your usual care plan.";log("Morning compartment · demo verified","Cue [1]. Not a pill or ingestion detector.","success")
 elif k=="double":med[1][2]="Warning";prompt="I noticed another compartment was opened. Please pause and ask your family or care team to check the box.";log("Possible double dose · demo alert","Cue [2]. Example Tue 08:05 → Wed 10:20 (2 h 15 min). Check with a caregiver or clinician.","warning")
 elif k=="uncertain":prompt="I can’t check the pill box clearly. Please ask someone you trust to look with you.";log("Could not check","Cue [3]. Uncertain visual state is surfaced for a person; no missed-dose claim is made.","warning")
 elif k=="glasses":last={"item":"Glasses","place":"Living room · coffee table","note":"SIMULATED location; no object tracking."};prompt="Your glasses were last seen on the living room coffee table. Ask someone to check there with you.";log("Glasses · last-seen demo","Cue [4]. Location is simulated; glasses are not recognized or tracked.")
 elif k=="refill":med[0][2]="Pending";prompt="The pill box may have been refilled. Please ask a caregiver to check it before taking anything.";log("Possible refill · demo cue","Cue [5]. Added pills are not recorded as a dose.")
 elif k=="reset":
  for m in med:m[2]="Pending"
  last=None;prompt="Demo reset. When you’re ready, show the pill box to the camera.";log("Demo reset","Simulated schedule and last-seen cue cleared.")
 else:raise HTTPException(404,"Unknown cue")
 return state()
if __name__=="__main__":
 import uvicorn
 print("Open http://127.0.0.1:8000");uvicorn.run(app,host="127.0.0.1",port=8000,log_level="warning")
