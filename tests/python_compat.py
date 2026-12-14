"""Python-compatibility probe: a DB written by Python Ouroboros Mem must open
in Rust MemoryCore and vice-versa. Run manually after cargo test.
Usage: python tests/python_compat.py <db-path>
"""
import sqlite3, sys
path = sys.argv[1] if len(sys.argv) > 1 else "compat.db"
conn = sqlite3.connect(path)
conn.execute("PRAGMA journal_mode=WAL")
conn.executescript(open(r"E:/Ouroboros Mem/src/ouroboros_mem/schema.py").read().split('DDL = """',1)[1].split('"""',1)[0])
conn.execute("INSERT INTO items (id,kind,content,source_type,source_trust,tier,importance,confidence,created_at,last_access,decay_rate,hash) VALUES ('M-1','episodic','部署窗口测试','interaction',0.9,'long',0.5,0.9,1.0,1.0,0.001,'deadbeef')")
conn.commit(); conn.close()
print("wrote", path)
