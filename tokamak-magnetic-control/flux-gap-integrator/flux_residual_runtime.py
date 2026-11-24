"""Shared bounded field correction, filtered at 2 kHz; no centroid or parameter updates."""
import numpy as np

class FluxResidual:
    def __init__(self,path):
        d=np.load(path)
        self.mean=d['feature_mean'];self.scale=d['feature_scale'];self.output_scale=d['output_scale']
        self.target_mean=d['target_mean'];self.target_projection=d['target_projection']
        self.W=[d[f'W{i}'] for i in range(3)];self.b=[d[f'b{i}'] for i in range(3)]
        self.alpha=.0005/(float(d['filter_tau'])+.0005);self.cap=float(d['cap_standard_deviations'])
        self.feature=np.empty(len(self.mean));self.reset()
    def reset(self):
        self.filtered=np.zeros(len(self.output_scale));self.target_source=None
    def __call__(self,coeff,points):
        if points is not self.target_source:
            self.target=(points.ravel()-self.target_mean)@self.target_projection;self.target_source=points
        self.feature[:129]=coeff;self.feature[129]=abs(coeff[-1]);self.feature[130]=coeff[-1]**2
        self.feature[131:]=self.target
        x=np.clip((self.feature-self.mean)/self.scale,-8,8).astype(np.float32)
        x=np.tanh(x@self.W[0]+self.b[0]);x=np.tanh(x@self.W[1]+self.b[1])
        self.raw=np.clip(x@self.W[2]+self.b[2],-self.cap,self.cap)*self.output_scale
        self.filtered+=self.alpha*(self.raw-self.filtered)
        return self.filtered
