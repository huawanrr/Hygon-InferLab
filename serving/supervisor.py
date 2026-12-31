import argparse
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import time

from aiohttp import web
from .config import read_config
from .gateway import Gateway
from .ledger import Ledger

def storage_for(args):
    if args.pg_env:
        from .postgres import PostgresLedger
        return PostgresLedger(args.pg_env,lease=args.lease)
    return Ledger(args.state,lease=args.lease)

def run_worker(sock,args):
    token=os.environ.get(args.token_env) if args.token_env else None
    storage=storage_for(args)
    backend=Gateway(args.config,storage,token=token,read_timeout=args.read_timeout)
    try:
        web.run_app(backend.application(),sock=sock,print=None,handler_cancellation=True,
                    shutdown_timeout=5,access_log=None)
    finally:storage.close()

def serve(args):
    if args.host!="127.0.0.1" and not args.token_env:raise ValueError("Use an authenticated endpoint")
    if args.token_env and not os.environ.get(args.token_env):raise ValueError("Missing gateway token")
    if not 1<=args.workers<=16:raise ValueError("Invalid replica count")
    os.umask(0o077)
    read_config(args.config)
    storage_for(args).close()
    ctx=mp.get_context("spawn")
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    children=[]
    failures=[]
    with socket.create_server((args.host,args.port),backlog=128) as sock:
        try:
            while not stopped:
                for p in tuple(children):
                    if not p.is_alive():
                        p.join()
                        print("worker_exit",p.pid,p.exitcode,flush=True)
                        children.remove(p)
                        failures.append(time.monotonic())
                failures=[v for v in failures if time.monotonic()-v<60]
                if len(failures)>=10:raise RuntimeError("Gateway worker restart limit")
                while len(children)<args.workers and not stopped:
                    p=ctx.Process(target=run_worker,args=(sock,args))
                    p.start()
                    print("worker_start",p.pid,flush=True)
                    children.append(p)
                time.sleep(.2)
        finally:
            for p in children:
                if p.is_alive():p.terminate()
            for p in children:
                p.join(timeout=8)
                if p.is_alive():p.kill()
                p.join()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True,type=Path)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--state",type=Path)
    group.add_argument("--pg-env")
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",default=8102,type=int)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--token-env")
    parser.add_argument("--lease",type=float,default=15.)
    parser.add_argument("--read-timeout",type=float,default=80.)
    serve(parser.parse_args())
