"""Validate a paid seed-search prefix in a separately authorized, bounded run.

The old ledger, including its final unresolved receipt, remains immutable.
No interrupted or unknown result is imported into the reusable response cache.
Only applicable to this one transition. It cannot extend the original deadline.
"""
import json
from pathlib import Path
from ..store import canonical, digest, file_digest, IntegrityError
from ..studies import media_relay as relay

FAILED = "model/seed/5/0/generate/0"
HOLD = 500000
def require(condition, msg):
    if not condition:
        raise IntegrityError("Seed continuation: "+msg)

def check_prefix(db, root, ref, *, thorough=True):
    from .live_pilot import _validated_dispatches
    root=Path(root)
    def artifact(ref):
        require(ref.startswith('artifacts/') and len(ref.split('/'))==2 and ref.endswith('.json'), 'bad evidence reference')
        p=root/ref
        require(not p.is_symlink() and file_digest(p)==p.stem, 'modified evidence')
        return json.loads(p.read_text())
    record=artifact(ref)
    require(record['version']==1 and record['unknown_call']==FAILED and record['unknown_tokens'] is None
        and record['reserved_tokens']==HOLD and record['authorized_segment'] is True, 'bad continuation scope')
    original=artifact(record['parent_spec_ref'])
    require(original['token_stop_threshold']==8000000 and original['max_calls']==400 and original['call_seconds']==600, 'unexpected original budget')
    ops=[tuple(v) for v in db.execute("SELECT key,request_hash,seconds,tokens,result_ref FROM live_operations WHERE kind='model' ORDER BY rowid LIMIT 17")]
    require(len(ops)==17 and digest(canonical(ops))==record['replayed_ops_sha256'], 'history differs')
    require(all(db.execute("SELECT input_hash,output_ref FROM calls WHERE key=?",('live-agent/'+k[6:-2],)).fetchone() is not None for k,*_ in ops),'incomplete cache')
    n=len(ops)
    used=sum(row[3] for row in ops)
    require(n==record['replayed_calls'] and used==record['recorded_tokens']==312013, 'prior debit mismatch')
    require(record['max_new_calls']==original['max_calls']-n-1 and
            record['stop_after_new_tokens']==original['token_stop_threshold']-used-HOLD, 'incorrect remaining allowance')
    if thorough:
        archive=root/'parent-ledger'
        policy=relay.RelayPolicy.from_mapping(json.loads((archive/'policy.json').read_text()))
        require(policy.identity==record['original_policy'] and policy.expires_at==record['deadline']
            and policy.max_calls==400 and policy.token_stop_threshold==8000000
            and policy.source_sha256==digest(canonical(original['implementation'])), 'prior policy mismatch')
        files={str(p.relative_to(archive)):file_digest(p) for p in sorted(archive.rglob('*.json'))}
        require(files==record['ledger_files'], 'old receipts changed')
        triples=[]
        for path in (archive/'claims').iterdir():
            a,b,c=[json.loads((path/name).read_text()) for name in ('claim.json','dispatch.json','response.json')]
            require(path.name==a['request']['request_id'], 'claim identity')
            triples.append((a,b,c))
        triples.sort(key=lambda t:t[1]['started_at'])
        require(len(triples)==18, 'unexpected number of prior attempts')
        previous=_validated_dispatches(triples[:-1],policy)
        require(previous['calls']==n and previous['tokens']==used, 'paid calls could not be reconciled')
        for (k,h,sec,t,r), (a,b,c) in zip(ops,triples[:-1]):
            require(b['observed_tokens']==t and b['returncode']==0 and not b['timed_out'], 'unexpected failed or uncounted prior call')
            require(tuple(db.execute("SELECT input_hash,output_ref FROM calls WHERE key=?",('live-agent/'+k[6:-2],)).fetchone())==(h,r),'request binding mismatch')
            answer=artifact(r)
            require(answer['synthetic'] is False and answer['model']==policy.model, 'synthetic or mismatched cached model')
        a,b,c=triples[-1]
        req=a['request']
        require(relay.validate_request(req,policy)==b['request_sha256']==a['request_sha256'], 'last request binding')
        process,response=relay.validate_response(c,req)
        require(b['usage_status']=='unknown' and b['observed_tokens'] is None and b['prior_observed_tokens']==used
             and b['synthetic'] is False and b['timed_out'] and process['timed_out'] and response is None
             and b['cli_diagnostics']['jsonl']['completed_count']==0 and b['cli_diagnostics']['agent_messages']['count']==0
             and b['request_sha256']==record['unknown_request_sha256'], 'unexpected timeout disposition')
    return record
