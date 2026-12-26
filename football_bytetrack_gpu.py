#!/usr/bin/env python3
"""GPU-ready football tracking with YOLO + Ultralytics ByteTrack."""
from __future__ import annotations
import argparse, csv, sys, time
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

VIDEO_EXTENSIONS={".mp4",".mkv",".avi",".mov",".m4v",".webm"}

def choose_device(requested:str)->str:
    requested=requested.lower()
    if requested=="cpu": return "cpu"
    if requested not in {"auto","cuda","0"}: return requested
    if torch.cuda.is_available(): return "0"
    if requested in {"cuda","0"}: print("Warning: CUDA requested but unavailable; using CPU.")
    return "cpu"

def find_videos(p:Path):
    if p.is_file(): return [p]
    if not p.is_dir(): raise FileNotFoundError(p)
    return sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in VIDEO_EXTENSIONS)

def stem_for(v:Path,root:Path):
    return v.stem if root.is_file() else "__".join(v.relative_to(root).with_suffix("").parts)

def process(model,video,root,out,device,imgsz,conf,iou,tracker,save_video,include_ball,half):
    stem=stem_for(video,root); csv_path=out/f"{stem}_tracks.csv"; vid_path=out/f"{stem}_tracked.mp4"
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise RuntimeError(f"Cannot open {video}")
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.0; w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer=cv2.VideoWriter(str(vid_path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h)) if save_video else None
    classes=[0,32] if include_ball else [0]; rows=0; frame_no=0; start=time.perf_counter()
    with csv_path.open("w",newline="",encoding="utf-8") as f:
        cw=csv.writer(f); cw.writerow(["VideoID","Frame","TrackID","Class","Score","X","Y","Width","Height","PlayerX","PlayerY"])
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame_no+=1
            result=model.track(source=frame,persist=True,tracker=str(tracker),classes=classes,conf=conf,iou=iou,imgsz=imgsz,device=device,half=half,verbose=False)[0]
            if result.boxes is not None and result.boxes.id is not None:
                boxes=result.boxes.xyxy.detach().cpu().numpy(); ids=result.boxes.id.int().cpu().tolist(); cls=result.boxes.cls.int().cpu().tolist(); scores=result.boxes.conf.cpu().tolist()
                for b,tid,c,s in zip(boxes,ids,cls,scores):
                    x1,y1,x2,y2=map(float,b); bw=x2-x1; bh=y2-y1
                    cw.writerow([stem,frame_no,tid,model.names[c],f"{s:.6f}",f"{x1:.3f}",f"{y1:.3f}",f"{bw:.3f}",f"{bh:.3f}",f"{x1+bw/2:.3f}",f"{y2:.3f}"]); rows+=1
            if writer is not None:
                annotated=result.plot()
                if annotated.shape[:2]!=(h,w): annotated=cv2.resize(annotated,(w,h))
                writer.write(annotated)
    cap.release()
    if writer is not None: writer.release()
    if device!="cpu": torch.cuda.synchronize()
    print(f"Finished {video.name}: {rows} rows in {time.perf_counter()-start:.1f}s; {csv_path}")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True); p.add_argument("--output",default="Tracked"); p.add_argument("--model",default="yolo11n.pt")
    p.add_argument("--device",default="auto"); p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--conf",type=float,default=0.10); p.add_argument("--iou",type=float,default=0.35)
    p.add_argument("--tracker",default="football_best_bytetrack.yaml"); p.add_argument("--save-video",action="store_true"); p.add_argument("--include-ball",action="store_true")
    p.add_argument("--no-half",action="store_true",help="Disable FP16 on CUDA")
    a=p.parse_args(); root=Path(a.input).expanduser().resolve(); out=Path(a.output).expanduser().resolve(); out.mkdir(parents=True,exist_ok=True)
    device=choose_device(a.device); half=(device!="cpu" and not a.no_half)
    if device!="cpu":
        torch.backends.cudnn.benchmark=True
        print(f"CUDA: {torch.cuda.get_device_name(int(device))}; FP16: {half}")
    else: print("Device: CPU")
    model=YOLO(a.model)
    for v in find_videos(root):

       stem = stem_for(v, root)
       csv_path = out / f"{stem}_tracks.csv"

       if csv_path.exists():
            print(f"SKIP (already completed): {v.name}")
            continue

       try:
            process(
              model,
              v,
              root,
              out,
              device,
              a.imgsz,
              a.conf,
              a.iou,
              Path(a.tracker).resolve(),
              a.save_video,
              a.include_ball,
              half,
            )
       except Exception as e:
             print(f"FAILED {v}: {e}", file=sys.stderr)

    return 0
if __name__=="__main__": raise SystemExit(main())
