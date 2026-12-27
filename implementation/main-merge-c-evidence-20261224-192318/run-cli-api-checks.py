import hashlib, json, os, shutil, sqlite3, subprocess, sys, threading, time, http.client
from datetime import date
from pathlib import Path
root=Path('/home/aether/Documents/fantasy/fantasy-projections')
scratch=Path('/tmp/opencode/main-c-20261224-183111')
py=str(root/'fantasy_projections/.venv/bin/python')
main_db=root/'data/player-projections.sqlite3'
temp_db=scratch/'api-temp.sqlite3'
if temp_db.exists(): temp_db.unlink()
shutil.copy2(main_db,temp_db)
env={k:v for k,v in os.environ.items() if k not in ('FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS','FANTASY_PROJECTIONS_COMPACT_INPUT_RETENTION_DAYS','FANTASY_PROJECTIONS_DB')}
env.update({
 'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','NUMEXPR_NUM_THREADS':'2',
 'PYTHONDONTWRITEBYTECODE':'1','PYTHONPYCACHEPREFIX':str(scratch/'pycache'),'TMPDIR':str(scratch/'tmp'),
 'PYTHONPATH':str(root),
})
os.makedirs(scratch/'tmp', exist_ok=True)
LEAGUE='1411448359499075584'; ROSTER='7'; PLAYER='1642846'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()
def db_state(path):
    con=sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    tables=[r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name") if not r[0].startswith('sqlite_')]
    counts={t: con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
    inputs=[r[0] for r in con.execute('SELECT name FROM inputs ORDER BY name')]
    con.close()
    return {'sha256':sha(path),'size':path.stat().st_size,'tables':len(tables),'counts':counts,'inputs':inputs}
before=db_state(temp_db)
cli_commands=[
 ['projections','--league',LEAGUE,'--roster',ROSTER],
 ['player-lookup','--league',LEAGUE,'--roster',ROSTER,'--player',PLAYER],
 ['player-history','--league',LEAGUE,'--roster',ROSTER,'--player',PLAYER,'--last-n','5','--window','appearances'],
 ['evaluate','--league',LEAGUE],
 ['scorecard','--league',LEAGUE],
 ['schedule','show','--league',LEAGUE],
 ['closing-audit'],
 ['final-coverage-audit'],
 ['period-audit'],
 ['part-i-readiness','--league',LEAGUE,'--roster',ROSTER],
]
cli_results={}
for cmd in cli_commands:
    t0=time.time()
    p=subprocess.run([py,'-m','fantasy_projections','--db',str(temp_db),*cmd],cwd=str(root),env=env,capture_output=True,text=True,timeout=180)
    name=('schedule show' if cmd[0]=='schedule' else ('part-i-readiness' if cmd[0]=='part-i-readiness' else cmd[0]))
    try: data=json.loads(p.stdout)
    except Exception: data=None
    cli_results[name]={'cmd':cmd,'returncode':p.returncode,'seconds':round(time.time()-t0,3),'stderr':p.stderr[-500:],'jsonOk':data is not None,'keys':sorted(data.keys()) if isinstance(data,dict) else None}
    if p.returncode!=0:
        cli_results[name]['stdout']=p.stdout[-1000:]
    elif isinstance(data,dict):
        if name=='projections':
            cli_results[name].update({'modelVersion':data.get('modelVersion'),'players':len(data.get('players') or []),'issuedAt':data.get('issuedAt'),'scoringVersion':data.get('scoringVersion')})
        elif name=='player-lookup':
            cli_results[name].update({'playerId':(data.get('player') or {}).get('id'),'projected':bool(data.get('games'))})
        elif name=='player-history':
            cli_results[name].update({'playerId':(data.get('player') or {}).get('id'),'hasHistory':bool(data.get('history')) or bool(data.get('games'))})
        elif name=='evaluate':
            cli_results[name].update({'models':len(data.get('models') or []),'recordCount':data.get('recordCount')})
        elif name=='scorecard':
            cli_results[name].update({'recordCount':data.get('recordCount'),'models':len(data.get('models') or [])})
        elif name=='schedule show':
            cli_results[name].update({'scheduleRevisionCount':data.get('scheduleRevisionCount'),'boundaryRevisionCount':data.get('boundaryRevisionCount'),'state':data.get('state')})
        elif name=='closing-audit':
            cli_results[name].update({'featureVersion':data.get('featureVersion'),'rows':(data.get('evidence') or {}).get('rows')})
        elif name=='part-i-readiness':
            cli_results[name]['invariants']=data.get('invariants')
            cli_results[name]['summaryRealEvidenceReady']=(data.get('summary') or {}).get('realEvidenceReadyItems')
            cli_results[name]['summaryPendingCount']=len((data.get('summary') or {}).get('pendingItems') or [])
# HTTP API checks in-process using normal handler
sys.path.insert(0,str(root))
from http.server import ThreadingHTTPServer
from fantasy_projections import __main__ as cli_main
server=ThreadingHTTPServer(('127.0.0.1',0),cli_main.handler(str(temp_db)))
thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
api_results={}
def request(method,path,body=None,headers=None):
    conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=30)
    try:
        conn.request(method,path,body=body,headers=headers or {})
        resp=conn.getresponse(); raw=resp.read()
        try: payload=json.loads(raw)
        except Exception: payload=None
        return resp.status,payload
    finally: conn.close()
try:
    gets=[
      ('health','/api/health'),
      ('openapi','/api/v1/openapi.json'),
      ('league_projections',f'/api/v1/leagues/{LEAGUE}/rosters/{ROSTER}/projections'),
      ('player_projections',f'/api/v1/leagues/{LEAGUE}/players/{PLAYER}/projections?scoreToBeat=22'),
      ('player_history',f'/api/v1/leagues/{LEAGUE}/players/{PLAYER}/history?lastN=5&window=appearances'),
      ('player_search',f'/api/v1/leagues/{LEAGUE}/players/search?q=Ace'),
      ('evaluation',f'/api/v1/leagues/{LEAGUE}/evaluation'),
      ('scorecard',f'/api/v1/leagues/{LEAGUE}/scorecard'),
      ('schedule',f'/api/v1/leagues/{LEAGUE}/schedule'),
      ('closing',f'/api/v1/leagues/{LEAGUE}/closing'),
    ]
    for name,path in gets:
        status,payload=request('GET',path)
        entry={'path':path,'httpStatus':status,'jsonOk':isinstance(payload,dict)}
        if isinstance(payload,dict):
            if name in ('league_projections','player_projections'):
                entry.update({'modelVersion':payload.get('modelVersion'),'players':len(payload.get('players') or []),'scoringVersion':payload.get('scoringVersion')})
            elif name=='player_history':
                entry.update({'hasHistory':bool(payload.get('history')) or bool(payload.get('games'))})
            elif name=='player_search':
                entry.update({'matches':len(payload.get('matches') or [])})
            elif name=='openapi':
                entry.update({'openapi':payload.get('openapi'),'paths':len(payload.get('paths') or {})})
            elif name=='health':
                entry.update({'apiStatus':payload.get('status'),'schemaVersion':payload.get('schemaVersion')})
            elif name=='evaluation':
                entry.update({'models':len(payload.get('models') or [])})
            elif name=='scorecard':
                entry.update({'recordCount':payload.get('recordCount')})
            elif name=='schedule':
                entry.update({'scheduleRevisionCount':payload.get('scheduleRevisionCount'),'state':payload.get('state')})
            elif name=='closing':
                entry.update({'featureVersion':payload.get('featureVersion'),'rows':(payload.get('evidence') or {}).get('rows')})
        api_results[name]=entry
    status,payload=request('POST',f'/api/v1/leagues/{LEAGUE}/refresh',body=json.dumps({'username':'user','retentionDays':-1}),headers={'Content-Type':'application/json'})
    api_results['refresh_invalid_retention']={'httpStatus':status,'error':(payload or {}).get('error') if isinstance(payload,dict) else None}
    status,payload=request('POST',f'/api/v1/leagues/{LEAGUE}/refresh',body='{}',headers={'Content-Type':'text/plain'})
    api_results['refresh_non_json_rejected']={'httpStatus':status,'error':(payload or {}).get('error') if isinstance(payload,dict) else None}
finally:
    server.shutdown(); server.server_close(); thread.join(timeout=5)
after=db_state(temp_db)
# Direct constraint checks using merged main source
import gzip
from fantasy_projections import model, lock_in, retention, thresholds, sources, joint, service
def scan_for_flag(obj, target='activationAllowed', value=True):
    found=[]
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k==target and v is value: found.append(True)
            found+=scan_for_flag(v,target,value)
    elif isinstance(obj,list):
        for v in obj: found+=scan_for_flag(v,target,value)
    return found
con=sqlite3.connect(f'file:{temp_db}?mode=ro',uri=True)
live_activation=[]
for name,body in con.execute('SELECT name, body FROM inputs'):
    try: val=json.loads(gzip.decompress(body))
    except Exception: continue
    if scan_for_flag(val,'activationAllowed',True): live_activation.append(name)
    if scan_for_flag(val,'candidateActive',True): live_activation.append(name+':candidateActive')
    if isinstance(val,dict) and val.get('active') is True: live_activation.append(name+':active')
table_names={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
con.close()
# Doubtful/Out official status zero forecast check
game={'id':'g1','week':9,'date':'2026-12-17','home':'DEN','away':'LAL','tipoff':'2026-12-18T02:00:00Z'}
player={'id':'1627750','team':'DEN'}
doubtful=model.forecast(player,game,[],{'pts':1},{'status':'Doubtful'})
out=model.forecast(player,game,[],{'pts':1},{'status':'Out'})
doubtful_comp=model.comparisons([doubtful],-2,9)[0]
out_comp=model.comparisons([out],-2,9)[0]
# Sleeper scoring bonuses check
line={'min':40.0,'fgm':18,'fga':25,'fg3m':3,'fg3a':7,'ftm':6,'fta':7,'oreb':5,'dreb':16,'reb':21,'ast':16,'stl':2,'blk':1,'tov':2,'pf':2,'pts':2*(18-3)+3*3+6}
weights={'pts':1,'reb':1,'ast':1,'dd':1.25,'td':2.5,'bonus_pt_40p':2.5,'bonus_pt_50p':5.0,'bonus_ast_15p':3.0,'bonus_reb_20p':3.0}
sleeper_score=model.score(line,weights)
try:
    retention_off=retention.resolve_retention_days()
    retention_explicit=retention.resolve_retention_days(14)
    retention_env_off=retention.resolve_retention_days(env=None)
except Exception as e:
    retention_off=retention_explicit=retention_env_off=f'ERR {e}'
try:
    compact_off=retention.resolve_compact_input_retention_days()
    compact_explicit=retention.resolve_compact_input_retention_days(14)
except Exception as e:
    compact_off=compact_explicit=f'ERR {e}'
checks={
 'modelVersion':model.VERSION,
 'lockInRule':lock_in.RULE,
 'lockInTieRule':lock_in.TIE_RULE,
 'thresholdOperator':thresholds.OPERATOR,
 'doubtfulP50':doubtful['projectedFpts']['p50'],
 'doubtfulBasis':doubtful.get('forecastBasis'),
 'doubtfulBeatProbability':doubtful_comp['games'][0]['pBeatsScoreIfPlays'],
 'outP50':out['projectedFpts']['p50'],
 'outBasis':out.get('forecastBasis'),
 'outBeatProbability':out_comp['games'][0]['pBeatsScoreIfPlays'],
 'sleeperBonusScore':sleeper_score,
 'sleeperBonusExpected':94.25,
 'validateLine':joint.validate_line(line),
 'retentionDefaultOff':retention_off is None,
 'retentionExplicit':retention_explicit,
 'compactRetentionDefaultOff':compact_off is None,
 'compactRetentionExplicit':compact_explicit,
 'rawPbpTableAbsent':'game_events' not in table_names,
 'liveArtifactsClaimingActivation':live_activation,
 'readinessInvariants':cli_results.get('part-i-readiness',{}).get('invariants'),
 'noMutationAfterReadRoutes':before['sha256']==after['sha256'] and before['counts']['snapshots']==after['counts']['snapshots']==10 and before['inputs']==after['inputs'],
 'before':before,
 'after':after,
}
ok=(
 cli_results['projections']['returncode']==0 and cli_results['projections']['players']>0 and
 cli_results['player-lookup']['returncode']==0 and
 cli_results['player-history']['returncode']==0 and
 cli_results['evaluate']['returncode']==0 and
 cli_results['scorecard']['returncode']==0 and
 cli_results['schedule show']['returncode']==0 and
 cli_results['closing-audit']['returncode']==0 and
 cli_results['final-coverage-audit']['returncode']==0 and
 cli_results['period-audit']['returncode']==0 and
 cli_results['part-i-readiness']['returncode']==0 and
 all(v['httpStatus']==200 for k,v in api_results.items() if k in ('health','openapi','league_projections','player_projections','player_history','player_search','evaluation','scorecard','schedule','closing')) and
 api_results['refresh_invalid_retention']['httpStatus']==400 and
 api_results['refresh_non_json_rejected']['httpStatus']==403 and
 checks['modelVersion']=='quarter-role-closing-6' and
 checks['lockInRule']=='FPTS > scoreToBeat' and
 checks['doubtfulP50']==0 and checks['outP50']==0 and
 checks['sleeperBonusScore']==94.25 and checks['validateLine'] is True and
 checks['retentionDefaultOff'] and checks['retentionExplicit']==14 and
 checks['compactRetentionDefaultOff'] and checks['compactRetentionExplicit']==14 and
 checks['rawPbpTableAbsent'] and checks['liveArtifactsClaimingActivation']==[] and
 checks['noMutationAfterReadRoutes'] and
 (checks['readinessInvariants'] or {}).get('defaultModelVersion')=='quarter-role-closing-6' and
 (checks['readinessInvariants'] or {}).get('defaultModelUnchanged') is True and
 (checks['readinessInvariants'] or {}).get('pruningDefaultOff') is True and
 (checks['readinessInvariants'] or {}).get('refreshPolicy')=='user_requested_only' and
 (checks['readinessInvariants'] or {}).get('rawPbpRetainedInDatabase') is False and
 (checks['readinessInvariants'] or {}).get('noActivationPerformed') is True
)
result={'schemaVersion':'main-c-cli-api-checks-1','ok':ok,'tempDb':str(temp_db),'cli':cli_results,'api':api_results,'checks':checks}
json.dump(result, open(scratch/'cli-api-checks.json','w'), indent=2, default=str)
print('CLI_API_CHECKS_OK', ok)
print('cli rc:', {k:(v['returncode'], round(v['seconds'],2)) for k,v in cli_results.items()})
print('api statuses:', {k:v['httpStatus'] for k,v in api_results.items()})
print('checks summary:', {k:checks[k] for k in ('modelVersion','lockInRule','doubtfulP50','outP50','sleeperBonusScore','retentionDefaultOff','retentionExplicit','compactRetentionDefaultOff','compactRetentionExplicit','rawPbpTableAbsent','liveArtifactsClaimingActivation','noMutationAfterReadRoutes')})
print('readiness invariants:', json.dumps(checks['readinessInvariants']))
