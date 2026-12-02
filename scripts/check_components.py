"""Run dependency-light component regression checks."""
import importlib.util,inspect,json,sys,traceback
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
results=[]
for path in sorted((root/'tests').glob('test_*.py')):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name,test in inspect.getmembers(module,inspect.isfunction):
        if not name.startswith('test_'):continue
        if inspect.signature(test).parameters:raise ValueError('Use pytest for tests with fixtures: '+name)
        try:test();results.append({'name':path.stem+'.'+name,'passed':True})
        except Exception:
            results.append({'name':path.stem+'.'+name,'passed':False,'error':traceback.format_exc()})
report={'passed':sum(r['passed'] for r in results),'total':len(results),'results':results}
print(json.dumps(report,indent=2))
raise SystemExit(int(report['passed']!=report['total']))
