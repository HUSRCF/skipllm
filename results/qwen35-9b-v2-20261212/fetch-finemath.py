"""Acquire the remaining FineMath slices from the pinned publisher revision."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

folder = Path(__file__).resolve().parent/"finemath-sources"
revision = "e92b25a616738fe95dc186b64dfb19f9c8525594"
source = json.loads((folder/"official-tree.json").read_text())
chosen = [r for r in source if r["path"].endswith(tuple(f"train-{i:05}-of-00064.parquet" for i in (1,2,3)))]
if len(chosen) != 3:
    raise ValueError("The publisher manifest did not contain the three pinned shards")

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def fetch(row):
    url = f"https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/{revision}/{row['path']}"
    p=folder/Path(row["path"]).name
    sha=row["lfs"]["oid"]
    if not p.is_file() or p.stat().st_size != row["size"] or digest(p) != sha:
        staged=p.with_suffix(".download")
        env={k:v for k,v in os.environ.items() if "proxy" not in k.lower()}
        log=p.with_suffix(".transfer.log")
        with log.open("a") as stream:
            cmd=["aria2c","--continue=true","--allow-overwrite=true","--auto-file-renaming=false","--summary-interval=60",
                 "--split=8","--max-connection-per-server=8","--min-split-size=4M","--max-tries=4",
                 "--connect-timeout=15","--timeout=60","--lowest-speed-limit=1024","--retry-wait=10",
                 "--checksum=sha-256="+sha, "--dir",str(folder),"--out",staged.name,url]
            for retry_delay in (15,30,60,120,None):
                result=subprocess.run(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT)
                if not result.returncode:
                    break
                if retry_delay is None:
                    result.check_returncode()
                print(f"{p.name}: aria2 exit {result.returncode}, resuming in {retry_delay}s",flush=True)
                time.sleep(retry_delay)
        if staged.stat().st_size != row["size"] or digest(staged) != sha:
            raise ValueError(f"FineMath shard checksum differs: {p}")
        staged.replace(p)
    print(f"Verified {p.name}",flush=True)
    return {"path":str(p),"sha256":sha,"bytes":row["size"],"source_url":url}

with ThreadPoolExecutor(max_workers=3) as pool:
    files=list(pool.map(fetch,chosen))
receipt=folder/"extension.json"
tmp=receipt.with_suffix(".tmp")
tmp.write_text(json.dumps({"revision":revision,"files":files},indent=2)+"\n")
tmp.replace(receipt)
