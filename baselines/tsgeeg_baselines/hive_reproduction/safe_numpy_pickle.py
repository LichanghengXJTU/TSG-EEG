"""Data-only pickle opcode interpreter: never imports/calls pickle GLOBAL/REDUCE.
Only decodes known NumPy ndarray/dtype literal records into arrays after parsing.
Original torch.load(weights_only=True) rejects file protocol5 FRAME under torch2.5.
"""
from pathlib import Path
from dataclasses import dataclass
import zipfile,pickletools,json,hashlib,csv
import numpy as np
import torch
@dataclass
class GlobalSymbol:
 module:str
 name:str
@dataclass
class ReducedSymbol:
 function:object
 args:object
 state:object=None

def data_only_parse(raw):
 stack=[];memo={};mark=object();globals_seen=[]
 def marked():
  ix=next(i for i in range(len(stack)-1,-1,-1) if stack[i] is mark)
  vals=stack[ix+1:];del stack[ix:];return vals
 for op,arg,pos in pickletools.genops(raw):
  n=op.name
  if n in ('PROTO','FRAME'):continue
  elif n=='EMPTY_DICT':stack.append({})
  elif n=='EMPTY_LIST':stack.append([])
  elif n=='MARK':stack.append(mark)
  elif n in ('SHORT_BINUNICODE','BINUNICODE','BININT1','BININT2','BININT','BINBYTES','SHORT_BINBYTES','BYTEARRAY8'):stack.append(arg)
  elif n=='NONE':stack.append(None)
  elif n=='NEWTRUE':stack.append(True)
  elif n=='NEWFALSE':stack.append(False)
  elif n=='MEMOIZE':memo[len(memo)]=stack[-1]
  elif n=='BINGET':stack.append(memo[arg])
  elif n=='STACK_GLOBAL':
   name=stack.pop();module=stack.pop()
   if (module,name) not in {('numpy','ndarray'),('numpy','dtype'),('numpy.core.multiarray','_reconstruct'),('numpy.core.numeric','_frombuffer')}:raise ValueError(('unexpected symbolic global',module,name))
   g=GlobalSymbol(module,name);globals_seen.append((module,name));stack.append(g)
  elif n=='TUPLE':stack.append(tuple(marked()))
  elif n.startswith('TUPLE'):
   count=int(n[-1]);values=tuple(stack[-count:]);del stack[-count:];stack.append(values)
  elif n=='REDUCE':
   args=stack.pop();fun=stack.pop();stack.append(ReducedSymbol(fun,args))
  elif n=='BUILD':
   state=stack.pop();obj=stack[-1]
   if not isinstance(obj,ReducedSymbol):raise ValueError('BUILD is not symbolic')
   obj.state=state
  elif n=='APPENDS':
   vals=marked();stack[-1].extend(vals)
  elif n=='SETITEMS':
   vals=marked();assert len(vals)%2==0
   for k,v in zip(vals[::2],vals[1::2]):stack[-1][k]=v
  elif n=='STOP':
   assert len(stack)==1;return stack[0],globals_seen
  else:raise ValueError(('unsupported opcode',n,pos))
 raise ValueError('No STOP')

def dtype(x):
 assert isinstance(x,ReducedSymbol) and x.function==GlobalSymbol('numpy','dtype')
 code=x.args[0];assert isinstance(code,str)
 d=np.dtype(code)
 if x.state and x.state[1] in ('<','>'):d=d.newbyteorder(x.state[1])
 return d

def decode(x):
 if not isinstance(x,ReducedSymbol):return x
 if x.function==GlobalSymbol('numpy.core.multiarray','_reconstruct'):
  version,shape,dt,fortran,payload=x.state
  d=dtype(dt)
  if d.hasobject:
   assert isinstance(payload,list);arr=np.asarray(payload,dtype=object)
  else:
   assert isinstance(payload,(bytes,bytearray));arr=np.frombuffer(payload,dtype=d)
  return arr.reshape(shape,order='F' if fortran else 'C')
 if x.function==GlobalSymbol('numpy.core.numeric','_frombuffer'):
  payload,dt,shape,order=x.args;d=dtype(dt);assert not d.hasobject
  return np.frombuffer(payload,dtype=d).reshape(shape,order=order)
 raise ValueError(('unhandled reducer symbol',x.function))
