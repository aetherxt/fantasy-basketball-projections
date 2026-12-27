"""Remove completed C-goal temporary work copies without following symlinks."""
import hashlib, json, os, shutil, stat, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/home/aether/Documents/fantasy/fantasy-projections')
WORK=ROOT/'fantasy_projections/subagent_work'
STATE=WORK/'fantasy-projections-merge-goal-corrective-c-20261223-180348-state.json'
OUT=Path(sys.argv[1])
EVIDENCE_DIR=Path(sys.argv[2]) if len(sys.argv)>2 else None

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def size_no_follow(path):
    st=os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or stat.S_ISREG(st.st_mode): return st.st_size
    total=0
    for base, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(base,d))]
        for d in os.listdir(base):
            p=os.path.join(base,d)
            if os.path.islink(p): total+=os.lstat(p).st_size
        for f in files:
            p=os.path.join(base,f)
            if not os.path.islink(p): total+=os.lstat(p).st_size
    return total

def safe_remove(path):
    path=Path(path)
    st=os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or stat.S_ISREG(st.st_mode):
        os.unlink(path)
    elif stat.S_ISDIR(st.st_mode):
        for entry in os.scandir(path):
            safe_remove(Path(entry.path))
        os.rmdir(path)
    else:
        raise RuntimeError(f'refusing non-regular path {path}')

def du_kb(path):
    return int(subprocess.check_output(['du','-sk',str(path)], text=True).split()[0])

def df_bytes(path):
    out=subprocess.check_output(['df','-B1',str(path)], text=True).splitlines()[1].split()
    return {'total':int(out[1]),'used':int(out[2]),'available':int(out[3]),'usePercent':out[4]}

state=json.loads(STATE.read_text())
# Safety: verify durable C artifacts in main before removal.
manifest=json.loads((ROOT/'implementation/integration-source-manifest-c-20261224T182720Z.json').read_text())
for rel,exp in manifest['integration']['sourceFiles'].items():
    p=ROOT/rel
    assert p.is_file() and p.stat().st_size==exp['bytes'] and sha(p)==exp['sha256'], f'source mismatch {rel}'
for rel,exp in manifest['integration']['supportFiles'].items():
    p=ROOT/rel
    assert p.is_file() and p.stat().st_size==exp['bytes'] and sha(p)==exp['sha256'], f'support mismatch {rel}'
for aid,entry in state['assignments'].items():
    assert (ROOT/entry['report']).is_file(), f'missing report {aid}'
    assert (ROOT/entry['patch']).is_file(), f'missing patch {aid}'
# verify integration evidence bundle checksums in main
ev=ROOT/'implementation/goal-corrective-c-integration-evidence-20261224T182720Z'
for line in (ev/'SHA256SUMS').read_text().splitlines():
    if not line.strip(): continue
    digest,name=line.split(None,1)
    p=ev/name.strip().lstrip('*')
    assert sha(p)==digest, f'evidence checksum mismatch {name}'
# expected targets
expected_dirs=set()
for aid,entry in state['assignments'].items():
    expected_dirs.add(WORK/Path(entry['track']).name)
expected_dirs.update({
    WORK/'fantasy-projections-baseline-goal-corrective-c-20261223-180348',
    WORK/'fantasy-projections-goal-corrective-c-shared-20261223-180348',
    WORK/'fantasy-projections-track-merge-goal-corrective-20261223-180348',
})
targets=sorted(expected_dirs | {STATE}, key=lambda p: str(p))
assert len(targets)==36, len(targets)
# validate work area contents exactly expected + protected entries
allowed_entries={p.name for p in targets} | {'README.md','data','fantasy-web','research'}
actual_entries={p.name for p in WORK.iterdir()}
assert actual_entries==allowed_entries, f'unexpected work area entries: {sorted(actual_entries-allowed_entries)} missing={sorted(allowed_entries-actual_entries)}'
for p in targets:
    assert p.exists() and not p.is_symlink(), f'target invalid {p}'
    assert p.parent==WORK, f'target outside work area {p}'
for name in ('README.md','data','fantasy-web','research'):
    p=WORK/name
    assert p.exists() or p.is_symlink(), f'protected entry missing {name}'
assert (WORK/'README.md').is_file() and not (WORK/'README.md').is_symlink()
symlinks_before={name: os.readlink(WORK/name) for name in ('data','fantasy-web','research')}
assert all((WORK/name).is_symlink() for name in symlinks_before)
# record storage and sizes before
pre={
 'collectedAtUtc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
 'workAreaListingBefore':sorted(os.listdir(WORK)),
 'workAreaDuKbBefore':du_kb(WORK),
 'dfBefore':df_bytes(ROOT),
 'removed':[],
}
for p in targets:
    rel=str(p.relative_to(ROOT))
    pre['removed'].append({'path':rel,'type':'file' if p.is_file() else 'directory','apparentBytes':size_no_follow(p)})
pre['removedTotalApparentBytes']=sum(x['apparentBytes'] for x in pre['removed'])
pre['removedTotalGiB']=round(pre['removedTotalApparentBytes']/1024**3,3)
# remove without following symlinks
for p in targets:
    safe_remove(p)
post={
 'collectedAtUtc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
 'workAreaListingAfter':sorted(os.listdir(WORK)),
 'workAreaDuKbAfter':du_kb(WORK),
 'dfAfter':df_bytes(ROOT),
 'symlinksAfter':{name: os.readlink(WORK/name) for name in ('data','fantasy-web','research')},
 'symlinkTargetsExistAfter':{name: os.path.exists(WORK/name) for name in ('data','fantasy-web','research')},
}
assert post['workAreaListingAfter']==['README.md','data','fantasy-web','research'], post['workAreaListingAfter']
assert post['symlinksAfter']==symlinks_before
assert all(post['symlinkTargetsExistAfter'].values())
result={
 'schemaVersion':'main-c-cleanup-summary-1',
 'runStamp':'20261223-180348',
 'status':'cleanup_complete',
 'pre':pre,
 'post':post,
 'retained':{
   'workArea':['README.md','data','fantasy-web','research'],
   'backups':sorted(str(Path('data/backups')/p) for p in os.listdir(ROOT/'data/backups') if p.endswith('.sqlite3')),
   'evidence':'implementation/goal-corrective-c-integration-evidence-20261224T182720Z',
   'integrationReport':'implementation/merge-checkpoint-c-20261224T182720Z.md',
   'integrationSourceManifest':'implementation/integration-source-manifest-c-20261224T182720Z.json',
   'integrationHandoff':'implementation/goal-corrective-c-integration-handoff-20261224T182720Z.json',
   'mergeLog':'implementation/merge-log-c-20261224T182720Z.json',
 },
}
OUT.write_text(json.dumps(result, indent=2))
print(json.dumps({'removedCount':len(pre['removed']),'removedTotalApparentBytes':pre['removedTotalApparentBytes'],'removedTotalGiB':pre['removedTotalGiB'],'workAreaListingAfter':post['workAreaListingAfter'],'workAreaDuKbBefore':pre['workAreaDuKbBefore'],'workAreaDuKbAfter':post['workAreaDuKbAfter'],'dfAvailableBefore':pre['dfBefore']['available'],'dfAvailableAfter':post['dfAfter']['available']}, indent=2))
