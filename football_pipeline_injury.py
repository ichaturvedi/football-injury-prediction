#!/usr/bin/env python3
"""
python football_pipeline_injury_id_evaluation_track_metrics_with_videos_ade_fde_only.py \
../bytetrack_python_gpu/CardClipsOut football_social_lstm_torchscript.pt results \
--sensor sensor.csv \
--injury-labels injury_labels_new.xlsx \
--ade-fde-only \
--ade-fde-split test \
--min-summary-track-length 50
"""

from pathlib import Path
import argparse, math
import cv2
import numpy as np
import pandas as pd
import torch

TRACK_COLS=['Frame','TrackID','X','Y','Width','Height']
SENSOR_COLS=['Position','Reaction_Time_ms','Sprint_Speed_10m_s','Agility_Score','Stress_Level_Score','Injury_Next_Season']
POSITIONS={'Goalkeeper':1,'Defender':2,'Midfielder':3,'Forward':4}

def read_tracks(path):
    d=pd.read_csv(path)
    missing=[c for c in TRACK_COLS if c not in d.columns]
    if missing: raise ValueError(f'Missing track columns: {missing}')
    for c in TRACK_COLS: d[c]=pd.to_numeric(d[c],errors='coerce')
    d=d.dropna(subset=TRACK_COLS).copy(); d[['Frame','TrackID']]=d[['Frame','TrackID']].astype(int)
    d['px']=d.X+d.Width/2; d['py']=d.Y+d.Height
    return d

def assign_teams(d,video=None):
    if 'Team' in d.columns:
        team=pd.to_numeric(d.Team,errors='coerce').fillna(0).astype(int)
        if (team>0).any(): d['Team']=team; return d
    colours={}
    if {'JerseyR','JerseyG','JerseyB'}.issubset(d.columns):
        for pid,g in d.groupby('TrackID'):
            x=g[['JerseyR','JerseyG','JerseyB']].apply(pd.to_numeric,errors='coerce').dropna().to_numpy(np.float32)
            if len(x): colours[int(pid)]=np.median(x,axis=0)
    if not colours and video:
        cap=cv2.VideoCapture(str(video))
        if not cap.isOpened(): raise ValueError(f'Cannot open video: {video}')
        samples={}; step=max(1,len(d)//500)
        for r in d.iloc[::step].itertuples():
            cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,int(r.Frame)-1)); ok,img=cap.read()
            if not ok: continue
            x=max(0,int(r.X+.25*r.Width)); y=max(0,int(r.Y+.20*r.Height)); w=max(1,int(.5*r.Width)); h=max(1,int(.35*r.Height))
            roi=img[y:min(img.shape[0],y+h),x:min(img.shape[1],x+w)]
            if roi.size<15: continue
            b,g,rr=cv2.mean(roi)[:3]; samples.setdefault(int(r.TrackID),[]).append([rr,g,b])
        cap.release(); colours={k:np.median(v,axis=0).astype(np.float32) for k,v in samples.items() if v}
    if len(colours)<2: d['Team']=1; return d
    ids=sorted(colours); data=np.stack([colours[i] for i in ids]).astype(np.float32)
    criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,1e-4)
    _,labels,_=cv2.kmeans(data,2,None,criteria,20,cv2.KMEANS_PP_CENTERS)
    mapping={pid:int(labels[i,0])+1 for i,pid in enumerate(ids)}
    d['Team']=d.TrackID.map(mapping).fillna(0).astype(int)
    return d

def build_sequences(d,obs,pred,grid,radius):
    maxy=max(1.,float(d.py.max())); frames={int(k):v for k,v in d.groupby('Frame')}; cell=2*radius/grid
    X,Y,M=[],[],[]
    for pid,p in d.groupby('TrackID'):
        p=p.sort_values('Frame').reset_index(drop=True)
        for s in range(len(p)-obs-pred+1):
            w=p.iloc[s:s+obs+pred]
            if not np.all(np.diff(w.Frame.to_numpy())==1): continue
            feat=np.zeros((obs,2+grid*grid),np.float32)
            for q in range(obs):
                cur=w.iloc[q]
                if q:
                    feat[q,0]=cur.px-w.iloc[q-1].px; feat[q,1]=cur.py-w.iloc[q-1].py
                for n in frames[int(cur.Frame)].itertuples():
                    if int(n.TrackID)==int(pid): continue
                    dx=n.px-cur.px; dy=n.py-cur.py
                    if abs(dx)<=radius and abs(dy)<=radius:
                        c=np.clip(int((dx+radius)/cell),0,grid-1); r=np.clip(int((dy+radius)/cell),0,grid-1); feat[q,2+r*grid+c]+=1
            last=w.iloc[obs-1]; future=w.iloc[obs:obs+pred]
            truth=np.column_stack((future.px-last.px,future.py-last.py)).reshape(-1)
            ratio=last.py/maxy; pos=1 if ratio<.15 else 2 if ratio<.4 else 3 if ratio<.7 else 4
            X.append(feat); Y.append(truth); M.append({'id':int(pid),'team':int(last.Team),'start':int(w.iloc[0].Frame),'position':pos})
    return np.asarray(X,np.float32),np.asarray(Y,float),M

def infer_pytorch(model_path,x,pred,use_cuda,batch,device_id):
    if use_cuda and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')
    device=torch.device(f'cuda:{device_id}' if use_cuda else 'cpu')
    model=torch.jit.load(str(model_path),map_location=device); model.eval()
    outputs=[]
    with torch.inference_mode():
        for begin in range(0,len(x),batch):
            tensor=torch.from_numpy(x[begin:begin+batch]).to(device,non_blocking=use_cuda)
            outputs.append(model(tensor).detach().cpu().numpy())
    y=np.concatenate(outputs).astype(float)
    if y.ndim!=2 or y.shape[1]!=2*pred: raise ValueError(f'Unexpected model output {y.shape}; expected [batch,{2*pred}]')
    print('PyTorch device:',device); return y

def player_metrics(y,meta,pred,dt):
    rows=[]
    for k,z in enumerate(meta):
        sp=ag=st=0.; pvx=pvy=0.
        for q in range(1,pred):
            vx=(y[k,2*q]-y[k,2*q-2])/dt; vy=(y[k,2*q+1]-y[k,2*q-1])/dt; speed=math.hypot(vx,vy); ps=math.hypot(pvx,pvy)
            angle=math.acos(np.clip((pvx*vx+pvy*vy)/(ps*speed),-1,1)) if ps*speed>1e-12 else 0.; acc=abs(speed-ps)/dt
            sp+=speed; ag+=angle; st+=.7*speed+.3*acc; pvx,pvy=vx,vy
        n=max(1,pred-1); rows.append([z['id'],z['team'],z['position'],1000*ag/n,sp/n,ag/n,st/n])
    m=pd.DataFrame(rows,columns=['Player_ID','Team','Position','Reaction_Time_ms','Sprint_Speed_10m_s','Agility_Score','Stress_Level_Score'])
    return m.groupby(['Player_ID','Team','Position'],as_index=False).mean()

def norm(v):
    v=np.asarray(v,float); lo,hi=v.min(),v.max(); return np.full(len(v),.5) if hi-lo<1e-12 else (v-lo)/(hi-lo)

def correct_hydraulics(raw, meta, metrics, pred, dt, coupling,
                       truth=None, adapt_pressure=False,
                       pressure_adapt_rate=0.05,
                       pressure_theta_min=0.25,
                       pressure_theta_max=2.0,
                       pressure_theta_initial=1.0,
                       pressure_boundary=0.5,
                       pressure_linear_gain=1.0,
                       pressure_robust_gain=0.35,
                       pressure_integral_gain=10.0):
    """Hydraulic/SMC correction with team pressure.

    During training, set adapt_pressure=True and provide truth. The true future
    team speed closes the adaptation loop. During testing, adapt_pressure must
    be False; pressure_theta_initial is then the frozen value learned from the
    training set and no future ground truth is used.
    """
    if not 0.0 <= coupling <= 1.0:
        raise ValueError("team_coupling must be in [0, 1]")
    if pressure_theta_min <= 0 or pressure_theta_max < pressure_theta_min:
        raise ValueError("Invalid pressure theta bounds")
    if pressure_boundary <= 0:
        raise ValueError("pressure_boundary must be > 0")
    if adapt_pressure and truth is None:
        raise ValueError("truth is required when adapt_pressure=True")

    corrected = raw.copy()
    metrics_unique = (metrics.sort_values('Player_ID')
                      .groupby('Player_ID', as_index=False).first())
    byid = metrics_unique.set_index('Player_ID').to_dict('index')
    groups = {}
    for i, z in enumerate(meta):
        groups.setdefault((z['team'], z['start']), []).append(i)

    diagnostics = []
    eps = 1e-9
    for (team, window_start), idxs in groups.items():
        desired = []
        truth_speeds = []
        for i in idxs:
            xy = raw[i].reshape(pred, 2)
            desired.append(np.r_[0.0,
                np.linalg.norm(np.diff(xy, axis=0), axis=1) / max(dt, eps)])
            if truth is not None:
                gt = truth[i].reshape(pred, 2)
                truth_speeds.append(np.r_[0.0,
                    np.linalg.norm(np.diff(gt, axis=0), axis=1) / max(dt, eps)])
        desired = np.asarray(desired, dtype=float)
        team_desired = desired.mean(axis=0)
        team_feedback = (np.asarray(truth_speeds, dtype=float).mean(axis=0)
                         if adapt_pressure else team_desired)

        base_pressure = np.zeros(pred, dtype=float)
        pressure_state = pressure_rate = 0.0
        for t in range(1, pred):
            acc = ((12.0 ** 2) * (team_desired[t] - pressure_state)
                   - 2.0 * 0.82 * 12.0 * pressure_rate)
            pressure_rate += dt * acc
            pressure_state += dt * pressure_rate
            base_pressure[t] = max(0.0, pressure_state)

        theta_hat = float(np.clip(pressure_theta_initial,
                                  pressure_theta_min,
                                  pressure_theta_max))
        theta_history = np.full(pred, theta_hat, dtype=float)
        pressure = theta_hat * base_pressure

        if adapt_pressure:
            for t in range(1, pred):
                estimated_pressure = theta_hat * base_pressure[t]
                feedback_error = estimated_pressure - team_feedback[t]
                sat_error = np.clip(feedback_error / pressure_boundary,
                                    -1.0, 1.0)
                theta_dot = -pressure_adapt_rate * base_pressure[t] * feedback_error
                theta_dot -= (pressure_adapt_rate * pressure_robust_gain
                              * sat_error)
                theta_hat = float(np.clip(theta_hat + dt * theta_dot,
                                          pressure_theta_min,
                                          pressure_theta_max))
                theta_history[t] = theta_hat
                pressure[t] = theta_hat * base_pressure[t]

        for local, i in enumerate(idxs):
            pm = byid.get(meta[i]['id'])
            if pm is None:
                continue
            wn = 15.0 * (0.8 + 0.4 * np.clip(
                pm['Stress_Level_Score'], 0.0, 1.0))
            response = response_rate = integral_state = 0.0
            gain = np.ones(pred, dtype=float)
            for t in range(1, pred):
                target = ((1.0 - coupling) * desired[local, t]
                          + coupling * pressure[t])
                acc = (wn * wn * (target - response)
                       - 2.0 * 0.78 * wn * response_rate)
                response_rate += dt * acc
                response += dt * response_rate
                error = response - target
                surface = error + pressure_integral_gain * integral_state
                sat_surface = np.clip(surface / pressure_boundary, -1.0, 1.0)
                integral_state += dt * (-pressure_integral_gain * integral_state
                                        + pressure_boundary * sat_surface)
                robust_response = (response
                                   - pressure_linear_gain * error
                                   - pressure_robust_gain * sat_surface)
                gain[t] = np.clip(
                    robust_response / (abs(desired[local, t]) + eps),
                    0.0, 1.25)
            src = raw[i].reshape(pred, 2)
            dst = corrected[i].reshape(pred, 2)
            dst[0] = src[0]
            for t in range(1, pred):
                dst[t] = dst[t - 1] + (src[t] - src[t - 1]) * gain[t]

        diagnostics.append({
            'Mode': 'closed_loop_train' if adapt_pressure else 'open_loop_test',
            'Team': int(team),
            'StartFrame': int(window_start),
            'PlayersInWindow': len(idxs),
            'ThetaInitial': float(theta_history[0]),
            'ThetaFinal': float(theta_history[-1]),
            'ThetaMean': float(theta_history.mean()),
            'MeanBasePressure': float(base_pressure.mean()),
            'MeanAdaptivePressure': float(pressure.mean()),
            'MeanPredictedTeamSpeed': float(team_desired.mean()),
            'MeanFeedbackTeamSpeed': float(team_feedback.mean())
        })
    return corrected, pd.DataFrame(diagnostics)

def add_risk(m,raw,corr,meta,pred):
    by={}
    for i,z in enumerate(meta): by.setdefault(z['id'],[]).extend(np.linalg.norm(raw[i].reshape(pred,2)-corr[i].reshape(pred,2),axis=1))
    m['Correction_Distance']=m.Player_ID.map(lambda p:np.mean(by.get(p,[0.])))
    m['Trajectory_Risk']=.1*norm(m.Reaction_Time_ms)+.2*norm(m.Sprint_Speed_10m_s)+.15*norm(m.Agility_Score)+.4*norm(m.Stress_Level_Score)+.15*norm(m.Correction_Distance)
    return m

def combined_risk(m,path,k,tw,sw):
    s=pd.read_csv(path); missing=[c for c in SENSOR_COLS if c not in s.columns]
    if missing: raise ValueError(f'Missing sensor columns: {missing}')
    s['Position']=s.Position.map(POSITIONS).fillna(pd.to_numeric(s.Position,errors='coerce')); feats=SENSOR_COLS[1:5]
    for c in feats+['Injury_Next_Season']: s[c]=pd.to_numeric(s[c],errors='coerce')
    s=s.dropna(subset=['Position']+feats+['Injury_Next_Season']); sd=s[feats].std(ddof=0).replace(0,1); tw,sw=tw/(tw+sw),sw/(tw+sw); rows=[]
    for p in m.itertuples():
        cand=s[s.Position==p.Position]
        if cand.empty: cand=s
        vec=np.array([getattr(p,c) for c in feats]); dist=np.sqrt((((cand[feats]-vec)/sd)**2).sum(axis=1)); take=np.argsort(dist.to_numpy())[:min(k,len(cand))]
        dn=dist.iloc[take].to_numpy(); labels=(cand.iloc[take].Injury_Next_Season.to_numpy()>=.5); weight=1/(dn+1e-9); sr=float((weight*labels).sum()/weight.sum()); cr=np.clip(tw*p.Trajectory_Risk+sw*sr,0,1)
        rows.append([p.Player_ID,p.Position,p.Trajectory_Risk,sr,int(sr>=.5),cr,len(take),dn[0],dn.mean(),0])
    o=pd.DataFrame(rows,columns=['Player_ID','Position','Trajectory_Risk','Sensor_KNN_Risk','Sensor_KNN_Class','Combined_Risk','K_Used','Nearest_Sensor_Distance','Mean_Neighbour_Distance','Injury_Next_Season']).sort_values('Combined_Risk',ascending=False)
    if len(o): o.iloc[0,o.columns.get_loc('Injury_Next_Season')]=1
    return o

def errors(p,y,n):
    d=np.linalg.norm(p.reshape(-1,n,2)-y.reshape(-1,n,2),axis=2); return d.mean(),d[:,-1].mean()


def per_track_errors(raw, corrected, truth, meta, pred, tracks, source_file,
                     split, min_track_length):
    """Return one row per TrackID, averaging ADE/FDE across its windows."""
    raw_d = np.linalg.norm(raw.reshape(-1, pred, 2) - truth.reshape(-1, pred, 2), axis=2)
    corrected_d = np.linalg.norm(corrected.reshape(-1, pred, 2) - truth.reshape(-1, pred, 2), axis=2)
    rows = []
    for track_id in sorted({int(z['id']) for z in meta}):
        idx = [i for i, z in enumerate(meta) if int(z['id']) == track_id]
        track_rows = tracks.loc[tracks['TrackID'] == track_id]
        track_length = int(len(track_rows))
        frame_span = int(track_rows['Frame'].max() - track_rows['Frame'].min() + 1) if track_length else 0
        rows.append({
            'Split': split, 'File': source_file, 'TrackID': track_id,
            'TrackLength': track_length, 'FrameSpan': frame_span, 'NumWindows': len(idx),
            'RawADE': float(raw_d[idx].mean()),
            'CorrectedADE': float(corrected_d[idx].mean()),
            'ADEGain': float(raw_d[idx].mean() - corrected_d[idx].mean()),
            'RawFDE': float(raw_d[idx, -1].mean()),
            'CorrectedFDE': float(corrected_d[idx, -1].mean()),
            'FDEGain': float(raw_d[idx, -1].mean() - corrected_d[idx, -1].mean()),
            'IncludedInFinalSummary': track_length >= min_track_length
        })
    return pd.DataFrame(rows)

def resolve_video_for_csv(csv_path, video_dir):
    """Match <clip>_tracks.csv to <clip>_tracked.<video extension>."""
    if video_dir is None:
        return None
    video_dir = Path(video_dir)
    if not video_dir.is_dir():
        raise ValueError(f"Video folder does not exist or is not a directory: {video_dir}")
    stem = csv_path.stem
    clip = stem[:-len('_tracks')] if stem.lower().endswith('_tracks') else stem
    extensions = ('.mp4', '.mkv', '.avi', '.mov', '.m4v', '.webm')
    candidates = []
    for ext in extensions:
        candidates.extend((video_dir / f"{clip}_tracked{ext}", video_dir / f"{clip}{ext}"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No matching video for {csv_path.name} in {video_dir}. "
        f"Expected {clip}_tracked.mp4 or {clip}.mp4 (or another supported extension)."
    )

def process(csv_path, model, out, a, adapt_pressure=False, frozen_theta=None, split='unknown'):

    out.mkdir(parents=True, exist_ok=True)

    video_path = resolve_video_for_csv(csv_path, a.videos) if a.videos else a.video
    if video_path:
        print(f"Team video for {csv_path.name}: {video_path}")
    d = assign_teams(
        read_tracks(csv_path),
        video_path
    )

    d.to_csv(
        out / "tracks_with_teams.csv",
        index=False
    )

    x, truth, meta = build_sequences(
        d,
        a.obs,
        a.pred,
        a.grid,
        a.radius
    )

    if len(x) == 0:
        raise ValueError(
            "No valid trajectory windows"
        )

    raw = infer_pytorch(
        model,
        x,
        a.pred,
        a.cuda,
        a.batch,
        a.device
    )

    metrics = player_metrics(
        raw,
        meta,
        a.pred,
        a.dt
    )

    theta_value = (a.pressure_theta_initial
                   if frozen_theta is None else frozen_theta)
    corrected, pressure_diagnostics = correct_hydraulics(
        raw, meta, metrics, a.pred, a.dt, a.team_coupling,
        truth=truth if adapt_pressure else None,
        adapt_pressure=adapt_pressure,
        pressure_adapt_rate=a.pressure_adapt_rate,
        pressure_theta_min=a.pressure_theta_min,
        pressure_theta_max=a.pressure_theta_max,
        pressure_theta_initial=theta_value,
        pressure_boundary=a.pressure_boundary,
        pressure_linear_gain=a.pressure_linear_gain,
        pressure_robust_gain=a.pressure_robust_gain,
        pressure_integral_gain=a.pressure_integral_gain
    )
    pressure_diagnostics.to_csv(
        out / "team_pressure_diagnostics.csv", index=False
    )

    metrics = add_risk(
        metrics,
        raw,
        corrected,
        meta,
        a.pred
    )

    pred_rows = []

    for i, z in enumerate(meta):
        for step in range(a.pred):
            pred_rows.append([
                z["id"],
                z["team"],
                z["start"],
                step + 1,
                raw[i, 2 * step],
                raw[i, 2 * step + 1],
                corrected[i, 2 * step],
                corrected[i, 2 * step + 1]
            ])

    pd.DataFrame(
        pred_rows,
        columns=[
            "TrackID",
            "Team",
            "StartFrame",
            "Step",
            "RawX",
            "RawY",
            "CorrectedX",
            "CorrectedY"
        ]
    ).to_csv(
        out / "predictions.csv",
        index=False
    )

    metrics.to_csv(
        out / "player_metrics.csv",
        index=False
    )

    risk_table = combined_risk(
        metrics,
        a.sensor,
        a.knn_k,
        a.trajectory_weight,
        a.sensor_weight
    )
    risk_table.to_csv(
        out / "combined_player_risk.csv",
        index=False
    )

    #
    # EXACTLY LIKE C++ ADE/FDE REPORTING
    #

    raw_ade, raw_fde = errors(
        raw,
        truth,
        a.pred
    )

    corrected_ade, corrected_fde = errors(
        corrected,
        truth,
        a.pred
    )

    track_accuracy = per_track_errors(
        raw, corrected, truth, meta, a.pred, d, csv_path.name, split,
        a.min_summary_track_length
    )
    track_accuracy.to_csv(out / "track_accuracy.csv", index=False)
    print("\nPer-track trajectory accuracy")
    print("-----------------------------")
    for row in track_accuracy.itertuples(index=False):
        marker = "included" if row.IncludedInFinalSummary else "excluded"
        print(f"Track {row.TrackID}: length={row.TrackLength}, windows={row.NumWindows}, "
              f"raw ADE={row.RawADE:.6f}, corrected ADE={row.CorrectedADE:.6f}, "
              f"raw FDE={row.RawFDE:.6f}, corrected FDE={row.CorrectedFDE:.6f} [{marker}]")

    pd.DataFrame(
        [[
            raw_ade,
            raw_fde,
            corrected_ade,
            corrected_fde,
            len(x)
        ]],
        columns=[
            "MeanRawADE",
            "MeanRawFDE",
            "MeanCorrectedADE",
            "MeanCorrectedFDE",
            "NumWindows"
        ]
    ).to_csv(
        out / "accuracy_summary.csv",
        index=False
    )

    print()
    print("Trajectory Accuracy")
    print("-------------------")
    print(f"Raw ADE       : {raw_ade:.6f}")
    print(f"Raw FDE       : {raw_fde:.6f}")
    print(f"Corrected ADE : {corrected_ade:.6f}")
    print(f"Corrected FDE : {corrected_fde:.6f}")
    print(
        f"ADE gain      : "
        f"{raw_ade - corrected_ade:.6f}"
    )

    print()
    print(
        f"Completed {csv_path.name}"
    )

    print(
        f"Windows = {len(x)}"
    )
    top_player_id = None
    max_combined_risk = float('nan')
    if len(risk_table):
        top_row = risk_table.iloc[0]
        top_player_id = int(top_row['Player_ID'])
        max_combined_risk = float(top_row['Combined_Risk'])
    return {
        'pressure_diagnostics': pressure_diagnostics,
        'raw_ade': raw_ade, 'raw_fde': raw_fde,
        'corrected_ade': corrected_ade, 'corrected_fde': corrected_fde,
        'num_windows': len(x), 'top_player_id': top_player_id,
        'max_combined_risk': max_combined_risk,
        'ranked_player_ids': risk_table['Player_ID'].astype(int).tolist(),
        'ranked_player_risks': risk_table['Combined_Risk'].astype(float).tolist(),
        'track_accuracy': track_accuracy.to_dict('records')
    }

def recalculate_saved_ade_fde(output_root, min_track_length=0, split="test"):
    """Recalculate overall ADE/FDE from saved per-track results only."""
    root = output_root / ("testing" if split == "test" else "training_calibration")
    files = sorted(root.glob("*/track_accuracy.csv"))
    if not files:
        raise ValueError(f"No saved track_accuracy.csv files found under {root}")
    rows = []
    required = ["TrackLength", "NumWindows", "RawADE", "CorrectedADE", "RawFDE", "CorrectedFDE"]
    for path in files:
        df = pd.read_csv(path)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        for c in required:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=required)
        df = df[(df.TrackLength >= min_track_length) & (df.NumWindows > 0)].copy()
        if len(df):
            df["SourceAccuracyFile"] = str(path)
            rows.append(df)
    if not rows:
        raise ValueError(f"No {split} tracks satisfy minimum length {min_track_length}")
    kept = pd.concat(rows, ignore_index=True)
    weights = kept.NumWindows.to_numpy(float)
    summary = {"Split": split, "MinimumTrackLength": int(min_track_length),
               "IncludedTracks": int(len(kept)), "TotalWindows": int(weights.sum())}
    for metric in ["RawADE", "RawFDE", "CorrectedADE", "CorrectedFDE"]:
        summary[f"Overall{metric}"] = float(np.average(kept[metric].to_numpy(float), weights=weights))
    kept.to_csv(output_root / f"{split}_ade_fde_included_tracks.csv", index=False)
    pd.DataFrame([summary]).to_csv(output_root / f"{split}_ade_fde_recalculated_summary.csv", index=False)
    print("\nRecalculated ADE/FDE only")
    print("-------------------------")
    print(f"Split                : {split}")
    print(f"Minimum track length : {min_track_length}")
    print(f"Included tracks      : {summary['IncludedTracks']}")
    print(f"Total windows        : {summary['TotalWindows']}")
    print(f"Overall raw ADE      : {summary['OverallRawADE']:.6f}")
    print(f"Overall raw FDE      : {summary['OverallRawFDE']:.6f}")
    print(f"Overall corrected ADE: {summary['OverallCorrectedADE']:.6f}")
    print(f"Overall corrected FDE: {summary['OverallCorrectedFDE']:.6f}")

def normalise_clip_name(value):
    """Match workbook *_tracked names to ByteTracker *_tracks.csv names."""
    key = Path(str(value).strip()).stem.lower()
    if key.endswith('_tracked'):
        key = key[:-len('_tracked')]
    if key.endswith('_tracks'):
        key = key[:-len('_tracks')]
    return key.rstrip('_- ')


def safe_divide(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def evaluate_saved_risk_tables(test_files, output_root, injury_labels, top_k_values):
    """Evaluate existing testing/<clip>/combined_player_risk.csv outputs only."""
    labels_by_clip = injury_labels.set_index('ClipKey').to_dict('index')
    top_k_values = sorted({int(k) for k in top_k_values if int(k) > 0})
    detail_rows, candidate_rows = [], []
    unmatched_files, missing_outputs = [], []
    saved_tables = list((output_root / 'testing').glob('*/combined_player_risk.csv'))

    for track_file in test_files:
        clip_key = normalise_clip_name(track_file.name)
        label = labels_by_clip.get(clip_key)
        if label is None:
            unmatched_files.append(track_file.name)
            continue
        risk_path = output_root / 'testing' / track_file.stem / 'combined_player_risk.csv'
        if not risk_path.exists():
            risk_path = next((q for q in saved_tables
                              if normalise_clip_name(q.parent.name) == clip_key), risk_path)
        if not risk_path.exists():
            missing_outputs.append(str(risk_path))
            continue

        risk = pd.read_csv(risk_path)
        required = ['Player_ID', 'Combined_Risk']
        missing = [c for c in required if c not in risk.columns]
        if missing:
            raise ValueError(f'{risk_path} is missing columns: {missing}')
        for c in required:
            risk[c] = pd.to_numeric(risk[c], errors='coerce')
        risk = (risk.dropna(subset=required)
                    .sort_values('Combined_Risk', ascending=False)
                    .drop_duplicates('Player_ID').reset_index(drop=True))
        risk['Player_ID'] = risk['Player_ID'].astype(int)
        ranked_ids = risk['Player_ID'].tolist()
        true_id = int(label['New Injury ID'])
        true_rank = ranked_ids.index(true_id) + 1 if true_id in ranked_ids else None
        row = {'File': track_file.name, 'MatchedClipKey': clip_key,
               'TrueInjuredPlayerID': true_id,
               'PredictedInjuredPlayerID': ranked_ids[0] if ranked_ids else None,
               'TruePlayerFoundInCandidates': true_rank is not None,
               'RankOfTruePlayer': true_rank,
               'ReciprocalRank': 1.0 / true_rank if true_rank else 0.0,
               'NumberOfCandidatePlayers': len(ranked_ids)}
        for k in top_k_values:
            row[f'Top{k}Correct'] = int(true_rank is not None and true_rank <= k)
        detail_rows.append(row)
        for rank, player_id in enumerate(ranked_ids, 1):
            candidate_rows.append({'File': track_file.name, 'PlayerID': player_id,
                'Rank': rank, 'CombinedRisk': float(risk.iloc[rank-1]['Combined_Risk']),
                'TrueClass': int(player_id == true_id),
                'PredictedClass': int(rank == 1)})

    if not detail_rows:
        raise ValueError('No saved risk tables matched the injury-label workbook')
    details, candidates = pd.DataFrame(detail_rows), pd.DataFrame(candidate_rows)
    details.to_csv(output_root / 'injury_player_identification_details.csv', index=False)
    candidates.to_csv(output_root / 'injury_player_candidate_predictions.csv', index=False)

    metrics = []
    for cls, name in [(0, 'Non-injured'), (1, 'Injured')]:
        truth = candidates.TrueClass.to_numpy() == cls
        pred = candidates.PredictedClass.to_numpy() == cls
        tp, fp = int(np.sum(truth & pred)), int(np.sum(~truth & pred))
        fn, tn = int(np.sum(truth & ~pred)), int(np.sum(~truth & ~pred))
        precision, recall = safe_divide(tp, tp + fp), safe_divide(tp, tp + fn)
        metrics.append({'Class': cls, 'ClassName': name, 'TP': tp, 'FP': fp,
            'FN': fn, 'TN': tn, 'Precision': precision, 'Recall': recall,
            'FMeasure': safe_divide(2 * precision * recall, precision + recall)})
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output_root / 'injury_classification_metrics.csv', index=False)

    summary = {**{f'Top{k}Accuracy': float(details[f'Top{k}Correct'].mean())
                 for k in top_k_values},
               'MeanReciprocalRank': float(details.ReciprocalRank.mean()),
               'TruePlayerCandidateCoverage': float(details.TruePlayerFoundInCandidates.mean()),
               'EvaluatedTestClips': len(details),
               'UnmatchedTrackFiles': len(unmatched_files),
               'MissingSavedRiskTables': len(missing_outputs)}
    pd.DataFrame([summary]).to_csv(
        output_root / 'injury_player_identification_summary.csv', index=False)
    print('\nEvaluation-only Injury Results\n------------------------------')
    for k in top_k_values:
        print(f'Top-{k} accuracy : {summary[f"Top{k}Accuracy"]:.6f}')
    print(f'MRR              : {summary["MeanReciprocalRank"]:.6f}')
    print(f'ID coverage      : {summary["TruePlayerCandidateCoverage"]:.6f}')
    print('\nPer-class metrics (top-1 classification)')
    print(metrics.to_string(index=False))
    if unmatched_files:
        (output_root / 'evaluation_unmatched_files.txt').write_text('\n'.join(unmatched_files))
    if missing_outputs:
        (output_root / 'evaluation_missing_outputs.txt').write_text('\n'.join(missing_outputs))

def load_injury_labels(path):
    labels = pd.read_excel(path, engine='openpyxl')
    missing = [c for c in ['Name', 'Injury ID'] if c not in labels.columns]
    if missing:
        raise ValueError(f'Missing injury-label columns: {missing}')
    labels = labels.copy()
    labels['ClipKey'] = labels['Name'].map(normalise_clip_name)
    labels['Injury ID'] = pd.to_numeric(labels['Injury ID'], errors='coerce')
    if labels['Injury ID'].isna().any():
        raise ValueError('Every Injury ID must be a numeric ByteTrack player ID')
    labels['Injury ID'] = labels['Injury ID'].astype(int)
    if labels['ClipKey'].duplicated().any():
        duplicates = labels.loc[labels['ClipKey'].duplicated(), 'Name'].tolist()
        raise ValueError(f'Duplicate injury labels for clips: {duplicates}')
    return labels

def select_index_range(files, start_index, end_index, label):
    """Return an inclusive, validated index range from a sorted file list."""
    if not files:
        raise ValueError("No CSV files found in input folder")
    if start_index < 0:
        raise ValueError(f"{label} start index must be >= 0")
    final = len(files) - 1 if end_index < 0 else end_index
    if final >= len(files):
        raise ValueError(
            f"{label} end index {final} exceeds last file index {len(files)-1}")
    if final < start_index:
        raise ValueError(f"{label} end index must be >= start index")
    return files[start_index:final + 1]


def main():
    p = argparse.ArgumentParser(
        description=(
            "Fit team-pressure dynamics with ground truth on indexed training "
            "files, then evaluate indexed test files without ground-truth feedback."
        )
    )
    p.add_argument('input', help='CSV file or folder containing all track CSV files')
    p.add_argument('model', help='TorchScript .pt file')
    p.add_argument('output')
    p.add_argument('--sensor', required=True)
    p.add_argument('--injury-labels', required=True)
    video_group = p.add_mutually_exclusive_group()
    video_group.add_argument('--video', help='One video used with every CSV')
    video_group.add_argument('--videos', help='Folder containing matching <clip>_tracked.mp4 videos')
    p.add_argument('--obs', type=int, default=12)
    p.add_argument('--pred', type=int, default=16)
    p.add_argument('--min-summary-track-length', type=int, default=0,
                   help='Minimum track rows for final track-level ADE/FDE summary; 0 includes all')
    p.add_argument('--grid', type=int, default=8)
    p.add_argument('--radius', type=float, default=150)
    p.add_argument('--dt', type=float, default=.04)
    p.add_argument('--cuda', action='store_true')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--device', type=int, default=0)

    p.add_argument('--train-start-file', type=int, default=0,
                   help='Inclusive training index in sorted CSV list')
    p.add_argument('--train-end-file', type=int, default=-1,
                   help='Inclusive final training index')
    p.add_argument('--test-start-file', type=int, default=None,
                   help='Inclusive test index; default is train-end-file + 1')
    p.add_argument('--test-end-file', type=int, default=-1,
                   help='Inclusive final test index; -1 means last CSV')

    p.add_argument('--team-coupling', type=float, default=.15)
    p.add_argument('--pressure-adapt-rate', type=float, default=0.05)
    p.add_argument('--pressure-theta-min', type=float, default=0.25)
    p.add_argument('--pressure-theta-max', type=float, default=2.0)
    p.add_argument('--pressure-theta-initial', type=float, default=1.0)
    p.add_argument('--pressure-boundary', type=float, default=0.5)
    p.add_argument('--pressure-linear-gain', type=float, default=1.0)
    p.add_argument('--pressure-robust-gain', type=float, default=0.35)
    p.add_argument('--pressure-integral-gain', type=float, default=10.0)
    p.add_argument('--knn-k', type=int, default=5)
    p.add_argument('--trajectory-weight', type=float, default=.5)
    p.add_argument('--sensor-weight', type=float, default=.5)
    p.add_argument('--evaluation-only', action='store_true',
                   help='Skip training/testing; evaluate existing risk outputs only')
    p.add_argument('--ade-fde-only', action='store_true',
                   help='Only recalculate ADE/FDE from saved track_accuracy.csv files')
    p.add_argument('--ade-fde-split', choices=['test', 'train'], default='test',
                   help='Split for --ade-fde-only; default: test')
    p.add_argument('--top-k', type=int, nargs='+', default=[1, 3, 5],
                   help='Top-k values to report; default: 1 3 5')
    a = p.parse_args()

    inp = Path(a.input)
    output_root = Path(a.output)
    output_root.mkdir(parents=True, exist_ok=True)

    if inp.is_file():
        raise ValueError(
            "Index splitting requires input to be a folder containing CSV files"
        )
    all_files = sorted(inp.glob('*.csv'))
    if not all_files:
        raise ValueError(f"No CSV files found in {inp}")
    if a.ade_fde_only:
        recalculate_saved_ade_fde(output_root, a.min_summary_track_length, a.ade_fde_split)
        print('Finished ADE/FDE-only recalculation; model inference and risk evaluation were skipped.')
        return
    if a.evaluation_only:
        evaluate_saved_risk_tables(
            all_files, output_root, load_injury_labels(a.injury_labels), a.top_k)
        print("Finished evaluation only. Training and trajectory testing were skipped.")
        return

    test_start = (a.train_end_file + 1
                  if a.test_start_file is None else a.test_start_file)
    train_files = select_index_range(
        all_files, a.train_start_file, a.train_end_file, "Training")
    test_files = select_index_range(
        all_files, test_start, a.test_end_file, "Testing")

    overlap = set(train_files).intersection(test_files)
    if overlap:
        names = ', '.join(x.name for x in sorted(overlap))
        raise ValueError(f"Training and testing ranges overlap: {names}")

    split_rows = []
    for index, file_path in enumerate(all_files):
        if file_path in train_files:
            split = 'train'
        elif file_path in test_files:
            split = 'test'
        else:
            split = 'unused'
        split_rows.append([index, file_path.name, split])
    pd.DataFrame(split_rows, columns=['Index', 'File', 'Split']).to_csv(
        output_root / 'file_split.csv', index=False)

    print(f"Total sorted CSV files: {len(all_files)}")
    print(
        f"Training indices: {a.train_start_file} to {a.train_end_file} "
        f"({len(train_files)} files)"
    )
    test_final = len(all_files) - 1 if a.test_end_file < 0 else a.test_end_file
    print(
        f"Testing indices : {test_start} to {test_final} "
        f"({len(test_files)} files)"
    )

    learned_theta = []
    train_results = []
    train_failed = 0
    calibration_root = output_root / 'training_calibration'
    for train_file in train_files:
        try:
            train_result = process(
                train_file,
                Path(a.model),
                calibration_root / train_file.stem,
                a,
                adapt_pressure=True,
                frozen_theta=a.pressure_theta_initial,
                split='train'
            )
            train_results.append(train_result)
            diagnostics = train_result['pressure_diagnostics']
            if len(diagnostics):
                learned_theta.extend(
                    diagnostics['ThetaFinal'].dropna().astype(float).tolist())
        except Exception as error:
            train_failed += 1
            print(f"Training failed for {train_file.name}: {error}")

    if train_failed:
        raise RuntimeError(
            f"Pressure fitting stopped: {train_failed} training file(s) failed"
        )
    if not learned_theta:
        raise ValueError("Training produced no team-pressure parameter estimates")

    frozen_theta = float(np.clip(
        np.mean(learned_theta),
        a.pressure_theta_min,
        a.pressure_theta_max
    ))
    pd.DataFrame([{
        'FrozenPressureTheta': frozen_theta,
        'TrainingGroups': len(learned_theta),
        'TrainingFiles': len(train_files),
        'TrainStartIndex': a.train_start_file,
        'TrainEndIndex': a.train_end_file,
        'TestStartIndex': test_start,
        'TestEndIndex': test_final
    }]).to_csv(output_root / 'learned_pressure_parameters.csv', index=False)
    print(f"Frozen pressure theta: {frozen_theta:.6f}")

    injury_labels = load_injury_labels(a.injury_labels)
    labels_by_clip = injury_labels.set_index('ClipKey').to_dict('index')
    test_failed = 0
    test_root = output_root / 'testing'
    test_results = []
    injury_rows = []

    for test_file in test_files:
        try:
            result = process(
                test_file,
                Path(a.model),
                test_root / test_file.stem,
                a,
                adapt_pressure=False,
                frozen_theta=frozen_theta,
                split='test'
            )
            test_results.append(result)

            label = labels_by_clip.get(normalise_clip_name(test_file.name))
            if label is None:
                print(f"No injury label matched {test_file.name}")
                continue

            true_id = int(label['Injury ID'])
            ranked_ids = result['ranked_player_ids']
            ranked_risks = result['ranked_player_risks']
            predicted_id = ranked_ids[0] if ranked_ids else None
            true_rank = ranked_ids.index(true_id) + 1 if true_id in ranked_ids else None
            true_risk = (ranked_risks[true_rank - 1]
                         if true_rank is not None else float('nan'))

            injury_rows.append({
                'File': test_file.name,
                'TrueInjuredPlayerID': true_id,
                'PredictedInjuredPlayerID': predicted_id,
                'TruePlayerFoundInCandidates': true_rank is not None,
                'RankOfTruePlayer': true_rank,
                'Top1Correct': int(true_rank == 1),
                'Top3Correct': int(true_rank is not None and true_rank <= 3),
                'ReciprocalRank': 1.0 / true_rank if true_rank else 0.0,
                'TruePlayerCombinedRisk': true_risk,
                'HighestCombinedRisk': result['max_combined_risk'],
                'NumberOfCandidatePlayers': len(ranked_ids)
            })
        except Exception as error:
            test_failed += 1
            print(f"Testing failed for {test_file.name}: {error}")

    all_track_rows = []
    for result in train_results + test_results:
        all_track_rows.extend(result.get('track_accuracy', []))
    if all_track_rows:
        all_track_accuracy = pd.DataFrame(all_track_rows)
        all_track_accuracy.to_csv(output_root / 'all_track_accuracy.csv', index=False)
        summary_rows = []
        for split_name in ['train', 'test']:
            mask = (all_track_accuracy['Split'] == split_name)
            included = all_track_accuracy.loc[mask & all_track_accuracy['IncludedInFinalSummary'].astype(bool)]
            if included.empty:
                continue
            row = {'Split': split_name,
                   'MinimumTrackLength': a.min_summary_track_length,
                   'IncludedTracks': int(len(included)),
                   'ExcludedTracks': int((mask & ~all_track_accuracy['IncludedInFinalSummary'].astype(bool)).sum())}
            for metric in ['RawADE', 'CorrectedADE', 'RawFDE', 'CorrectedFDE']:
                row[f'{metric}Mean'] = float(included[metric].mean())
                row[f'{metric}Variance'] = float(included[metric].var(ddof=0))
            summary_rows.append(row)
        if summary_rows:
            track_summary = pd.DataFrame(summary_rows)
            track_summary.to_csv(output_root / 'train_test_track_accuracy_summary.csv', index=False)
            print("\nTrain/Test Track-level ADE/FDE Summary")
            print("--------------------------------------")
            print(track_summary.to_string(index=False))

    if test_results:
        total_windows = sum(r['num_windows'] for r in test_results)
        if total_windows <= 0:
            raise ValueError('Successful test files produced no trajectory windows')
        summary = {
            'AverageRawADE': sum(r['raw_ade'] * r['num_windows'] for r in test_results) / total_windows,
            'AverageRawFDE': sum(r['raw_fde'] * r['num_windows'] for r in test_results) / total_windows,
            'AverageCorrectedADE': sum(r['corrected_ade'] * r['num_windows'] for r in test_results) / total_windows,
            'AverageCorrectedFDE': sum(r['corrected_fde'] * r['num_windows'] for r in test_results) / total_windows,
            'TotalTestWindows': total_windows,
            'SuccessfulTestFiles': len(test_results),
            'FailedTestFiles': test_failed
        }
        pd.DataFrame([summary]).to_csv(
            output_root / 'overall_test_accuracy_summary.csv', index=False)
        print("\nOverall Test Trajectory Accuracy")
        print("--------------------------------")
        print(f"Average raw ADE       : {summary['AverageRawADE']:.6f}")
        print(f"Average raw FDE       : {summary['AverageRawFDE']:.6f}")
        print(f"Average corrected ADE : {summary['AverageCorrectedADE']:.6f}")
        print(f"Average corrected FDE : {summary['AverageCorrectedFDE']:.6f}")
        print(f"Total tested windows  : {total_windows}")

    if injury_rows:
        injury_details = pd.DataFrame(injury_rows)
        injury_details.to_csv(
            output_root / 'injury_player_identification_details.csv', index=False)
        evaluated = len(injury_details)
        found = int(injury_details['TruePlayerFoundInCandidates'].sum())
        localisation = {
            'Top1Accuracy': float(injury_details['Top1Correct'].mean()),
            'Top3Accuracy': float(injury_details['Top3Correct'].mean()),
            'MeanReciprocalRank': float(injury_details['ReciprocalRank'].mean()),
            'TruePlayerCandidateCoverage': found / evaluated,
            'EvaluatedTestClips': evaluated,
            'TruePlayersFoundInCandidates': found,
            'TruePlayersMissingFromCandidates': evaluated - found
        }
        pd.DataFrame([localisation]).to_csv(
            output_root / 'injury_player_identification_summary.csv', index=False)
        print("\nInjured Player Identification")
        print("-----------------------------")
        print(f"Top-1 accuracy : {localisation['Top1Accuracy']:.6f}")
        print(f"Top-3 accuracy : {localisation['Top3Accuracy']:.6f}")
        print(f"MRR            : {localisation['MeanReciprocalRank']:.6f}")
        print(f"ID coverage    : {localisation['TruePlayerCandidateCoverage']:.6f}")
        print(f"Evaluated clips: {evaluated}")
    else:
        print('No tested files matched the injury-label workbook')

    print(f"Finished. Training={len(train_files)}, testing completed={len(test_files)-test_failed}, "
          f"testing failed={test_failed}")
    raise SystemExit(1 if test_failed else 0)


if __name__ == '__main__':
    main()
