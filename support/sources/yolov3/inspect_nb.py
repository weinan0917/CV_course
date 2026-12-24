import json, pathlib
p=pathlib.Path('yolo_detect.ipynb'); d=json.loads(p.read_text())
for i,c in enumerate(d['cells']):
 s=''.join(c.get('source',[]))
 if 'cuda' in s or 'weights' in s or 'test.py' in s: print('\nCELL',i,'\n',s[:2000])
