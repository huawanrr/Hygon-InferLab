import json
import os
from tempfile import mkstemp

def publish(path,data):
    payload=json.dumps(data,separators=(",",":"),allow_nan=False).encode()
    fd,name=mkstemp(dir=path.parent,prefix=".publishing-")
    try:
        with os.fdopen(fd,"wb") as out:
            out.write(payload)
        os.link(name,path)
    finally:
        os.unlink(name)
