"""Run one guarded CPU session per clip and compare with intact recognition."""
import argparse
from pathlib import Path
import json
import os
import re
import subprocess
import time
import wave
import numpy as np
from transcripts import normalize,distance

root=Path('.runtime')

def align(a,b):
    # Each cell holds total, substitutions, deletions and insertions.
    row=[(j,0,0,j) for j in range(len(b)+1)]
    for i,x in enumerate(a,1):
        prev=row
        row=[(i,0,i,0)]
        for j,y in enumerate(b,1):
            def add(cell,k):
                z=list(cell)
                z[0]+=1
                z[k]+=1
                return tuple(z)
            row.append(prev[j-1] if x==y else min(add(prev[j-1],1),add(prev[j],2),add(row[-1],3)))
    d,s,missing,extra=row[-1]
    assert d==distance(a,b)
    return dict(words=len(a),distance=d,substituted=s,missing=missing,extra=extra)

def prepare(path,lang,long):
    with wave.open(str(root/'article-audio'/(lang+'.wav')),'rb') as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000)
        signal=np.frombuffer(f.readframes(f.getnframes()),'<i2')
    path.mkdir(parents=True,exist_ok=False)
    # Cut through a high-energy 20 ms frame near the midpoint.
    frames=signal[:len(signal)//320*320].reshape(-1,320).astype(float)
    power=np.mean(frames**2,axis=1)
    start=len(power)//2-25
    cut=(start+int(power[start:start+50].argmax()))*320+160
    files={}
    for name,x in [('whole',signal),('left',signal[:cut]),('right',signal[cut:])]:
        files[name]=x
    if long:
        files['repeated']=np.tile(signal,4)
    for name,x in files.items():
        with wave.open(str(path/(name+'.wav')),'wb') as f:
            f.setparams((1,2,16000,len(x),'NONE','NONE'))
            f.writeframes(x.tobytes())
    return files

def run(path,lang,long):
    files=prepare(path,lang,long)
    order=['whole','left','right','whole']+(['repeated','repeated'] if long else [])
    cmd=[root/'crispasr-zenbook-a16/crispasr','--no-gpu','--no-timestamps','-t','2',
         '-m',root/'downloads/cohere-transcribe-2-nano-q8_0.gguf','-l',lang]
    for clip in order:
        cmd.extend(['-f',path/(clip+'.wav')])
    start=time.monotonic()
    ready=None
    times=[]
    with (path/'text').open('w') as out,(path/'trace').open('w') as log:
        with subprocess.Popen(cmd,env=dict(os.environ,CRISPASR_GGUF_REPACK='1'),
                              stdout=out,stderr=subprocess.PIPE,text=True) as p:
            for line in p.stderr:
                if ready is None and 'crispasr: audio:' in line:
                    ready=time.monotonic()-start
                log.write(line)
                m=re.search(r'transcribed [0-9.]+s audio in ([0-9.]+)s',line)
                if m:
                    times.append(float(m[1]))
        if p.returncode:
            raise RuntimeError(p.returncode)
    lines=[normalize(x).split() for x in (path/'text').read_text().splitlines() if x.strip()]
    if len(lines)!=len(order) or len(times)!=len(order) or not ready:
        raise ValueError('inspect local logs for incomplete output')
    common=[n for n in range(1,min(len(lines[1]),len(lines[2]))+1) if lines[1][-n:]==lines[2][:n]]
    return dict(lang=lang,cut_s=len(files['left'])/16000,start_to_first_audio_s=ready,
        runs=[dict(clip=k,audio_s=len(files[k])/16000,processing_s=t) for k,t in zip(order,times)],
        repeat_agreement=lines[0]==lines[3],boundary_repeat=max(common,default=0),
        stitched=align(lines[0],lines[1]+lines[2]))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('lang',choices=['en','ar'])
    p.add_argument('--long',action='store_true')
    a=p.parse_args()
    print(json.dumps(run(a.output,a.lang,a.long),indent=2))
