"""Reference checks for 5.1 input packets; app must implement all gates in TЗ."""
from pathlib import Path
import json
from jsonschema import Draft202012Validator
ROOT=Path(__file__).parent
def validate(packet):
    role=packet['agent_id']
    Draft202012Validator(json.loads((ROOT/'schemas'/f'{role}.input.schema.json').read_text(encoding='utf-8'))).validate(packet)
    ctx=packet['dataset_context']; evidence=packet['evidence']; calcs=packet['calculations']
    if role=='A03' and ctx['media_availability']!='PRESENT': raise ValueError('SKIPPED_NOT_APPLICABLE: media not available')
    if ctx['source_variant']=='A' and role=='A03': raise ValueError('SKIPPED_NOT_APPLICABLE: source variant A')
    if len({e['evidence_id'] for e in evidence})!=len(evidence): raise ValueError('duplicate evidence ID')
    for e in evidence:
        if e['source_id'] not in packet['approved_source_ids']: raise ValueError('unapproved source')
        if e['partition']=='holdout' and not(role=='A08' and packet['phase']=='TESTING' and ctx['holdout_authorized']): raise ValueError('unapproved holdout')
        m=e['measurement']
        if m is not None:
            if m['variable_id'] not in ctx['allowed_variable_ids']: raise ValueError('unapproved variable')
            if m['block_id'] not in ctx['block_ids']: raise ValueError('unapproved block')
            if m['value_status']=='MISSING' and e['excerpt_or_value'] is not None: raise ValueError('missing represented as observed')
    for c in calcs:
        if c['pair_id'] is not None and c['pair_id'] not in ctx['allowed_pair_ids']: raise ValueError('unapproved pair')
        if c['family_id'] is not None and c['family_id'] not in ctx['allowed_family_ids']: raise ValueError('unapproved family')
        if c['partition']=='holdout' and packet['phase'] not in ('TESTING','SYNTHESIS','FINAL_VERIFY','EDITING'): raise ValueError('holdout calculation too early')
    return True
