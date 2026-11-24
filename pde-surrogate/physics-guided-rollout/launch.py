"""Pin one complete package directory for the duration of inference."""
import os,sys,runpy
from pathlib import Path
if len(sys.argv)!=3:raise SystemExit('usage: bash infer.sh INPUT_DIR OUTPUT_DIR')
inputs,outputs=[str(Path(p).resolve()) for p in sys.argv[1:]]
package_fd=os.open(Path(__file__).parent,os.O_RDONLY|os.O_DIRECTORY)
package_path=f'/proc/self/fd/{package_fd}'
os.environ['PDE_SURROGATE_PACKAGE_DIR']=package_path
sys.path.insert(0,package_path)
sys.argv=[package_path+'/predict.py',inputs,outputs]
runpy.run_path(sys.argv[0],run_name='__main__')
