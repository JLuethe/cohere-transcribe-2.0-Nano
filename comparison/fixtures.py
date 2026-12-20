"""CrispASR and archived HexEngine mel comparisons using identical filter weights."""
from pathlib import Path
import ctypes as c
import json
import subprocess
import wave
import numpy as np
from gguf import GGUFReader

root=Path('.runtime')
out=root/'hex-archive'
model=root/'downloads/cohere-transcribe-2-nano-q8_0.gguf'


def write(path, samples, sr):
    with wave.open(str(path),'wb') as f:
        f.setnchannels(1 if samples.ndim==1 else samples.shape[1])
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(samples.astype('<i2').tobytes())


def prepare():
    arrays={t.name:t.data for t in GGUFReader(str(model)).tensors if t.name.startswith('fe.')}
    with (out/'filters.bin').open('wb') as f:
        for name,shape in [('fe.mel_fb',(128,257)),('fe.window',(400,))]:
            assert arrays[name].shape==shape and arrays[name].dtype==np.float32
            arrays[name].tofile(f)
    n=16001
    t=np.arange(n)
    signals={'silence':np.zeros(n),'impulse':(t==0)*16384,
             'tone':np.round(15000*np.sin(2*np.pi*440*t/16000))}
    for name,x in signals.items():
        write(out/(name+'.wav'),x,16000)
    stereo=np.column_stack((signals['tone'],signals['tone']*.5)).astype('<i2')
    stereo=np.repeat(stereo,3,axis=0)
    write(out/'stereo.wav',stereo,48000)
    ref=stereo.reshape(n,3,2).mean(axis=(1,2))/32768
    signals['stereo']=ref*32768
    return signals


class Params(c.Structure):
    _fields_=[('threads',c.c_int),('verbosity',c.c_int),('gpu',c.c_bool),
              ('tokens',c.c_int),('timestamps',c.c_bool),('mode',c.c_int),('beam',c.c_int)]


def run():
    signals=prepare()
    ggml=c.CDLL(str(root/"crispasr-zenbook-a16/libggml.so.1"))
    ggml.ggml_backend_load_all_from_path.argtypes=[c.c_char_p]
    ggml.ggml_backend_load_all_from_path.restype=None
    ggml.ggml_backend_load_all_from_path(bytes((root/"crispasr-zenbook-a16").resolve()))
    lib=c.CDLL(str(root/'crispasr-zenbook-a16/libcrispasr.so.1'))
    floats=c.POINTER(c.c_float)
    def bind(name,ret,*args):
        f=getattr(lib,'cohere_v2_'+name)
        f.argtypes=args
        f.restype=ret
        return f
    params=bind('context_default_params',Params)()
    params.threads=1
    params.gpu=False
    ctx=bind('init_from_file',c.c_void_p,c.c_char_p,Params)(bytes(model),params)
    if not ctx:
        raise RuntimeError("CrispASR initialization failed")
    mel=bind('compute_mel',floats,c.c_void_p,floats,c.c_int,c.POINTER(c.c_int))
    release=c.CDLL(None).free
    release.argtypes=[c.c_void_p]
    release.restype=None
    report={}
    try:
        for name,x in signals.items():
            raw=out/(name+'.f32')
            subprocess.run([out/'frontend',out/'filters.bin',out/(name+'.wav'),raw],check=True)
            a=np.fromfile(raw,dtype='<f4').reshape(-1,128)
            y=(x/32768).astype('f4')
            count=c.c_int()
            ptr=mel(ctx,y.ctypes.data_as(floats),len(y),c.byref(count))
            if not ptr:
                raise RuntimeError('empty mel')
            b=np.ctypeslib.as_array(ptr,shape=(count.value,128)).copy()
            release(ptr)
            assert len(b)==len(x)//160 and len(a)==len(b)+1 and not a[-1].any()
            delta=np.abs(a[:-1]-b)
            report[name]=dict(frames=len(b),extra_masked_frames=1,max_abs=float(delta.max()),
                              first=float(delta[0].max()),last=float(delta[-1].max()),
                              mean_abs=float(delta.mean()))
    finally:
        bind('free',None,c.c_void_p)(ctx)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    run()
