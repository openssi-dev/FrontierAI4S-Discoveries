import json, os, pathlib, sys
root = pathlib.Path(__file__).resolve().parent
manifest = json.loads((root / 'model_manifest.json').read_text())
config = (root / manifest['model_config']).resolve()
if not config.is_relative_to(root):
    raise ValueError('manifest path escapes package')
generation = config.parent
script = generation / ('legacy-infer.sh' if generation == root else 'infer.sh')
os.execv('/bin/bash', ['bash', str(script), *sys.argv[1:]])
