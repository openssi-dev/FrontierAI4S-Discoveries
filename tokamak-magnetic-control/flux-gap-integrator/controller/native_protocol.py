"""Efficient resident JSON-lines transport; standard JSON handles reset/close and fallback."""
import ctypes,json,sys
from pathlib import Path
import numpy as np

lib=ctypes.CDLL(str(Path(__file__).with_name('protocol_kernel.so')))
parse=lib.parse_act;parse.argtypes=[ctypes.c_char_p,ctypes.c_void_p,ctypes.c_void_p];parse.restype=ctypes.c_int
format_action=lib.format_action
format_action.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int];format_action.restype=ctypes.c_int

def serve(controller_class,protocol):
    ctl=controller_class();obs=np.empty(585);span=np.empty(2,dtype=np.int64)
    buffer=ctypes.create_string_buffer(1024);obs_ptr=obs.ctypes.data;span_ptr=span.ctypes.data
    sink=sys.stdout.buffer
    for raw in sys.stdin.buffer:
        if parse(raw,obs_ptr,span_ptr):
            action=ctl.act(obs)
            n=format_action(action.ctypes.data,buffer,len(buffer))
            if n<0:raise ValueError('Non-finite or unformattable action')
            sink.write(b'{"request_id":'+raw[span[0]:span[1]]+b',"action":'+buffer.value+b'}\n')
            sink.flush();continue
        req=json.loads(raw)
        if req.get('protocol')!=protocol:raise ValueError('unsupported protocol')
        reply={'request_id':req['request_id']}
        if req['op']=='reset':
            ctl.reset(req['action_low'],req['action_high']);reply['ready']=True
        elif req['op']=='act':reply['action']=ctl.act(req['observation']).tolist()
        elif req['op']=='close':
            reply['closed']=True
            sink.write((json.dumps(reply)+'\n').encode());sink.flush();return
        else:raise ValueError('unsupported operation')
        sink.write((json.dumps(reply)+'\n').encode());sink.flush()
