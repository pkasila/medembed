"""Fetch only pinned reference files for numerical parity tests and provenance."""
import hashlib
import json
from pathlib import Path
import urllib.request

REPOS={
 'lptext':('FereshteShakeri/few-shot-MedVLMs','9bc2af516bd25b8a5b87d7dfc4f67b90fdfe600f'),
 'sstext':('jusiro/SS-Text','4bc0c9e3b7b9e0f090079bcc51d7aa852806e91f')}
FILES={
 'lptext_adapters.py':('lptext','CXR-VLM/cxrvlms/transferability/modeling/adapters.py'),
 'lptext_utils.py':('lptext','CXR-VLM/cxrvlms/transferability/modeling/utils.py'),
 'sstext.py':('sstext','solvers/sstext.py'),
 'sstext_models.py':('sstext','modeling/adapters/models.py')}


def main():
    out=Path('runs/peer-comparison/upstream');out.mkdir(parents=True,exist_ok=True)
    metadata={}
    for name,(kind,path) in FILES.items():
        repo,commit=REPOS[kind]
        url=f'https://raw.githubusercontent.com/{repo}/{commit}/{path}'
        target=out/name
        data=target.read_bytes() if target.exists() else urllib.request.urlopen(url).read()
        if not target.exists():target.write_bytes(data)
        metadata[name]={'sha256':hashlib.sha256(data).hexdigest(),'relative_path':kind+'/'+path}
    metadata.update({k:{'repo':r,'commit':c} for k,(r,c) in REPOS.items()})
    target=out/'sources.json'
    # Existing studies retain their original snapshot metadata representation.
    if target.exists():
        old=json.loads(target.read_text())
        for k in FILES:
            if old[k]['sha256']!=metadata[k]['sha256']:raise ValueError('Reference source hash mismatch')
    else:target.write_text(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
