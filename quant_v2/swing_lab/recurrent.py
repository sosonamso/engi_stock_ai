"""Small LSTM / reset-after GRU encoders, fully trained with backpropagation.

Only the final recurrent state is concatenated with the signal-date tabular
features. No state is carried between samples, symbols or calendar years.
"""
import numpy as np
from .network import Network, sigmoid


class Recurrent(Network):
    def __init__(self, dims, hidden, seed, seq_shape, kind='lstm', width=12, dtype=np.float64):
        assert kind in ('lstm', 'gru') and seq_shape[0] >= 2 and seq_shape[1] > 0
        self.rng = np.random.default_rng(seed)
        self.kind, self.width, self.seq_shape = kind, width, seq_shape
        self.params = []

        def matrix(inputs, outputs, scale=1.):
            return (self.rng.standard_normal((inputs,outputs))*scale/np.sqrt(inputs)).astype(dtype)

        gates = width*(4 if kind=='lstm' else 3)
        bias = np.zeros(gates, dtype=dtype)
        bias[:width] = 1.  # Retain memory in the forget / retention gate.
        self.params.extend([matrix(seq_shape[1],gates),bias,matrix(width,gates)])
        size = dims+width
        for n in (*hidden,4):
            self.params.extend([matrix(size,n, .08 if n==4 else 1.25),np.zeros(n,dtype=dtype)])
            size = n
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.step = 0

    def forward(self, x, seq=None, training=False):
        assert seq.shape == (len(x), *self.seq_shape)
        wx,b,wh = self.params[:3]
        h = np.zeros((len(x),self.width), dtype=wx.dtype)
        cell = np.zeros_like(h)
        history = []
        inputs = (seq@wx + b).transpose(1,0,2)
        for a in inputs:
            recurrent = h@wh
            if self.kind == 'lstm':
                f,i,o,g = np.split(a+recurrent,4,axis=1)
                f,i,o,g = sigmoid(f),sigmoid(i),sigmoid(o),np.tanh(g)
                previous = cell
                cell = f*cell+i*g
                u = np.tanh(cell)
                history.append((h,previous,f,i,o,g,u))
                h = o*u
            else:
                z,r = np.split(sigmoid(a[:,:2*self.width]+recurrent[:,:2*self.width]),2,axis=1)
                linear = recurrent[:,2*self.width:]
                g = np.tanh(a[:,2*self.width:]+r*linear)
                history.append((h,z,r,g,linear))
                h = z*h+(1-z)*g
        a = np.column_stack([x,h])
        dense = []
        for j in range(3,len(self.params),2):
            u = a@self.params[j]+self.params[j+1]
            if j+2 == len(self.params):
                dense.append((a,None))
                return u,(seq,history,dense)
            mask = np.where(u >= 0,1.,.1).astype(u.dtype)
            if training:
                mask *= (self.rng.random(u.shape) >= .12)/.88
            dense.append((a,mask))
            a = u*mask

    def backward(self, cache, dy):
        seq,history,dense = cache
        grad = [None]*len(self.params)
        for j in range(len(self.params)-2,2,-2):
            x,mask = dense[(j-3)//2]
            if mask is not None:
                dy = dy*mask
            grad[j],grad[j+1] = x.T@dy,dy.sum(0)
            dy = dy@self.params[j].T
        dh = dy[:,-self.width:]
        dc = np.zeros_like(dh)
        wx,b,wh = self.params[:3]
        dx,db,dw = np.zeros_like(wx),np.zeros_like(b),np.zeros_like(wh)
        for j in reversed(range(len(history))):
            if self.kind=='lstm':
                h,prev,f,i,o,g,u = history[j]
                dc = dc+dh*o*(1-u*u)
                da = dr = np.column_stack([dc*prev*f*(1-f),dc*g*i*(1-i),
                                           dh*u*o*(1-o),dc*i*(1-g*g)])
                dc = dc*f
                dh = dr@wh.T
            else:
                h,z,r,g,linear = history[j]
                dz = dh*(h-g)*z*(1-z)
                dg = dh*(1-z)*(1-g*g)
                reset = dg*linear*r*(1-r)
                da = np.column_stack([dz,reset,dg])
                dr = np.column_stack([dz,reset,dg*r])
                dh = dh*z+dr@wh.T
            dx += seq[:,j].T@da
            db += da.sum(0)
            dw += h.T@dr
        grad[:3] = [dx,db,dw]
        return grad

    def update(self, grads, lr):
        # Regularize only matrices. Recurrent weights occupy an additional slot.
        self.step += 1
        rate = lr*np.sqrt(1-.999**self.step)/(1-.9**self.step)
        scale = min(1.,5./max(1.e-10,np.sqrt(sum((g*g).sum()for g in grads))))
        for g,p,m,v in zip(grads,self.params,self.m,self.v):
            g = g*scale+(.0001*p if p.ndim==2 else 0.)
            m *= .9
            m += .1*g
            v *= .999
            v += .001*g*g
            p -= rate*m/(np.sqrt(v)+1.e-7)
