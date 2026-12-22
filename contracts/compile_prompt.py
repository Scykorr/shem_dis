from pathlib import Path
import json,sys,hashlib
ROOT=Path(__file__).parent
agent=sys.argv[1]
profile=sys.argv[2] if len(sys.argv)>2 else 'full'
assert agent in {f'A{i:02}' for i in range(1,12)} and profile in {'full','compact'}
schema=json.loads((ROOT/'schemas'/f'{agent}.output.schema.json').read_text(encoding='utf-8'))
if profile=='compact':
    defs=schema.pop('$defs'); used=set()
    def visit(x):
        if isinstance(x,dict):
            if '$ref' in x and x['$ref'].startswith('#/$defs/'):
                key=x['$ref'].split('/')[-1]
                if key not in used: used.add(key); visit(defs[key])
            for val in x.values(): visit(val)
        elif isinstance(x,list):
            for val in x: visit(val)
    visit(schema); schema['$defs']={key:defs[key] for key in sorted(used)}
instruction=(ROOT/'prompts/common.txt').read_text(encoding='utf-8')+'\n'+(ROOT/'prompts'/f'{agent}.txt').read_text(encoding='utf-8')
if agent=='A07':
    instruction+='\nОбязательные якоря оценивания: '+(ROOT/'rubric.json').read_text(encoding='utf-8')
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps({'system_instruction':instruction,'response_schema':schema,'prompt_hash':hashlib.sha256(instruction.encode()).hexdigest(),'profile':profile},ensure_ascii=False))
