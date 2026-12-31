from contextlib import contextmanager
import os
import time
from .ledger import Ledger,SCHEMA,StorageError


class SQL:
    def __init__(self,connection):
        self.connection=connection

    def execute(self,statement,args=()):
        return self.connection.execute(statement.replace("?","%s"),args)


class PostgresLedger(Ledger):
    def __init__(self,variable,lease=15.,history=1800.,health=10.,max_entries=10000):
        from psycopg import Error
        from psycopg_pool import ConnectionPool,PoolTimeout,PoolClosed
        self.configure(time.time,lease,history,health,max_entries)
        self.failures=(Error,PoolTimeout,PoolClosed,OSError)
        connection=os.environ.get(variable)
        if not connection:raise ValueError("Missing PostgreSQL connection secret")
        self.connections=ConnectionPool(conninfo=connection,min_size=1,max_size=6,timeout=2,check=ConnectionPool.check_connection,
            kwargs=dict(connect_timeout=3,application_name="bw_gateway"),open=True)
        try:
            with self.edit() as db:
                db.execute("CREATE SCHEMA IF NOT EXISTS bw_agent_v1")
                for statement in SCHEMA.split(";"):
                    if statement.strip():db.execute(statement)
        except BaseException:
            self.close()
            raise

    @contextmanager
    def transaction(self,write):
        try:
            with self.connections.connection() as connection:
                connection.execute("SET LOCAL statement_timeout = '3s'")
                connection.execute("SET LOCAL lock_timeout = '1800ms'")
                connection.execute("SET LOCAL search_path TO bw_agent_v1,pg_catalog")
                if write:connection.execute("SELECT pg_advisory_xact_lock(1836900136,6)")
                yield SQL(connection)
        except self.failures:
            raise StorageError("Shared state unavailable") from None

    def instant(self,db):
        return db.execute("SELECT extract(epoch FROM clock_timestamp())::double precision").fetchone()[0]

    def timestamp(self):
        with self.read() as db:return self.instant(db)

    def read(self):
        return self.transaction(False)

    def edit(self):
        return self.transaction(True)

    def close(self):
        self.connections.close()
