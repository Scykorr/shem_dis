from pathlib import Path
from jsonschema import Draft202012Validator
import json,subprocess,sys
ROOT=Path(__file__).parent
for i in range(1,12):
    role=f'A{i:02}'
    for direction in ('input','output'):
        schema=json.loads((ROOT/'schemas'/f'{role}.{direction}.schema.json').read_text(encoding='utf-8'))
        Draft202012Validator.check_schema(schema)
    valid={'schema_version':'5.0-reg.1','agent_id':role,'run_id':'r','task_id':'t','status':'BLOCKED','output':None,'limitations':['нет необходимых данных'],'required_actions':['предоставить пакет']}
    v=Draft202012Validator(schema)
    v.validate(valid)
    assert not v.is_valid(dict(valid,agent_id='A99'))
    assert not v.is_valid(dict(valid,status='OK'))
    assert not v.is_valid(dict(valid,limitations=[]))
    for profile in ('full','compact'):
        compiled=json.loads(subprocess.check_output([sys.executable,str(ROOT/'compile_prompt.py'),role,profile], encoding='utf-8'))
        Draft202012Validator.check_schema(compiled['response_schema'])
        Draft202012Validator(compiled['response_schema']).validate(valid)
for direction in ('input','output'):
    Draft202012Validator(json.loads((ROOT/'schemas'/f'A01.{direction}.schema.json').read_text(encoding='utf-8'))).validate(json.loads((ROOT/'tests'/f'A01.example.{direction}.json').read_text(encoding='utf-8')))
print('PASS: 22 schemas, 11 blocked examples, 33 negative checks, 22 compiled profiles. Behavioral tests NOT RUN.')
