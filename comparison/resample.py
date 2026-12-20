"""Instrument an isolated copy of the archive just before pre-emphasis."""
from pathlib import Path
import tempfile
import subprocess
import wave
import json
import numpy as np

root=Path('.runtime/hex-archive').resolve()
src=(root/'runtime/cohere2.c').read_text()
anchor='/* Apply 0.97 preemphasis in-place'
if src.count(anchor)!=1:
    raise RuntimeError('unexpected archive')
src=src.replace(anchor,'''if (fwrite(src,sizeof(float),n_samp,stdout)!=(size_t)n_samp) exit(6);
        '''+anchor)
results={}
with tempfile.TemporaryDirectory(dir=root) as directory:
    d=Path(directory)
    (d/'cohere2.c').write_text(src)
    (d/'frontend.c').write_text(Path('comparison/frontend.c').read_text())
    subprocess.run(['gcc','-O2','-march=armv8.6-a+dotprod+i8mm+fp16+bf16+lse+rcpc','-pthread',
                    '-I'+str(root/'runtime'),'-o',d/'probe',d/'frontend.c','-lm','-ldl','-licui18n','-licuuc'],check=True)
    for rate in (8000,16000,44100,48000):
        x=np.random.default_rng(rate).integers(-32768,32768,(rate+5,2),dtype='<i2')
        with wave.open(str(d/'test.wav'),'wb') as f:
            f.setparams((2,2,rate,len(x),'NONE','NONE'))
            f.writeframes(x.tobytes())
        raw=subprocess.check_output([d/'probe',root/'filters.bin',d/'test.wav',d/'mel'])
        got=np.frombuffer(raw,dtype='<f4')
        mono=x.mean(axis=1)/32768
        indices=np.arange(len(x)*16000//rate+1)*rate
        if rate>16000:
            boundaries=indices//16000
            expected=np.diff(np.r_[0.,mono.cumsum()][boundaries])/np.diff(boundaries)
        else:
            expected=np.interp(indices[:-1]/16000,np.arange(len(x)),mono)
        if expected.shape!=got.shape:
            raise ValueError(rate)
        error=float(np.max(np.abs(got-expected)))
        results[rate]=dict(samples=len(got),max_abs=error)
print(json.dumps(results,indent=2,allow_nan=False))
if any(x['max_abs']>1e-6 for x in results.values()):
    raise SystemExit(1)
