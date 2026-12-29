from pathlib import Path
from jsonschema import Draft202012Validator
import json,subprocess,sys
ROOT=Path(__file__).parent
for i in range(1,12):
    role=f'A{i:02}'
    for direction in ('input','output'):
        schema=json.loads((ROOT/'schemas'/f'{role}.{direction}.schema.json').read_text(encoding='utf-8'))
        Draft202012Validator.check_schema(schema)
    valid={'schema_version':'5.3-reg.1','agent_id':role,'run_id':'r','task_id':'t','status':'BLOCKED','output':None,'limitations':['нет необходимых данных'],'required_actions':['предоставить пакет']}
    v=Draft202012Validator(schema)
    v.validate(valid)
    assert not v.is_valid(dict(valid,agent_id='A99'))
    assert not v.is_valid(dict(valid,status='OK'))
    assert not v.is_valid(dict(valid,limitations=[]))
    for profile in ('full','compact'):
        compiled=json.loads(subprocess.check_output([sys.executable,str(ROOT/'compile_prompt.py'),role,profile],encoding='utf-8'))
        Draft202012Validator.check_schema(compiled['response_schema'])
        Draft202012Validator(compiled['response_schema']).validate(valid)
for direction in ('input','output'):
    Draft202012Validator(json.loads((ROOT/'schemas'/f'A01.{direction}.schema.json').read_text(encoding='utf-8'))).validate(json.loads((ROOT/'tests'/f'A01.example.{direction}.json').read_text(encoding='utf-8')))
from copy import deepcopy
from validate_packet import validate
manifest_schema=json.loads((ROOT/'schemas/analysis_manifest.schema.json').read_text(encoding='utf-8'))
Draft202012Validator.check_schema(manifest_schema)
Draft202012Validator(manifest_schema).validate(json.loads((ROOT/'tests/manifest.example.json').read_text(encoding='utf-8')))
packet=json.loads((ROOT/'tests/A01.example.input.json').read_text(encoding='utf-8')); assert validate(packet)
for defect in ('holdout','source','variable','block','duplicate','missing_zero'):
    bad=deepcopy(packet)
    if defect=='holdout':bad['evidence'][0]['partition']='holdout'
    elif defect=='source':bad['evidence'][0]['source_id']='unknown'
    elif defect=='variable':bad['evidence'][0]['measurement']['variable_id']='unknown'
    elif defect=='block':bad['evidence'][0]['measurement']['block_id']='unknown'
    elif defect=='duplicate':bad['evidence'].append(deepcopy(bad['evidence'][0]))
    elif defect=='missing_zero':
        bad['evidence'][0]['measurement']['value_status']='MISSING';bad['evidence'][0]['excerpt_or_value']=0
    try:validate(bad)
    except ValueError:pass
    else:raise AssertionError(defect)
for extra in ('integration_result', 'media_annotation', 'survey_observation'):
    schema=json.loads((ROOT/'schemas'/f'{extra}.schema.json').read_text(encoding='utf-8'))
    Draft202012Validator.check_schema(schema)
print('PASS: 23 role schemas + 3 MAHD 5.3 schemas, 11 blocked examples, 33 structural negatives, 22 compiled profiles, input/output and manifest fixtures, 6 additional reference checks. Model behavior tests NOT RUN.')

