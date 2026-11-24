"""Generic package-local mean calibration; measured source gate and bounded compute."""
import json,time
from pathlib import Path
import numpy as np

class MeanCalibration:
    def __init__(self,package,domain="known"):
        self.meta=json.loads((Path(package)/'mean_calibration.json').read_text());assert domain in ['known','unseen'];self.active=self.meta.get(domain+'_active',self.meta['active'] if domain=='known' else False);self.meta['anchor']=self.meta.get('unseen_anchor',self.meta['anchor']) if domain=='unseen' else self.meta['anchor'];self.gpu_available=False;self.diagnostics={'active':self.active,'anchor':self.meta['anchor'],'GPU_available':False,'domain':domain}
        if self.active:
            try:
                import torch
                torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;self.gpu_available=torch.cuda.is_available()
            except ImportError:pass
            self.diagnostics['GPU_available']=self.gpu_available

    def adjust(self,counts,delta,population_mean,sampled_mean,direct_index):
        if not self.active:return counts,{'active':False,'reason':'source accuracy rule rejected'}
        start=time.time();anchor=population_mean if self.meta['anchor']=='population' else sampled_mean;target=np.maximum(anchor+delta,0);use_gpu=self.gpu_available and counts.shape[0]*counts.shape[1]<=self.meta['maximum_GPU_dense_elements']
        if use_gpu:
            from count_mean_calibration_gpu import calibrate
        else:
            from count_mean_calibration_cpu import calibrate
        result,diagnostic=calibrate(counts,target,direct_index,ridge=self.meta['ridge'],max_iterations=self.meta['maximum_iterations'],log_bound=self.meta['log_multiplier_bound']);diagnostic.update(engine='GPU_float64' if use_gpu else 'CPU_sparse_float64',anchor=self.meta['anchor'],seconds=time.time()-start);return result,diagnostic
