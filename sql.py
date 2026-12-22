"""
import_to_mysql.py
==================
Importa el CSV completo a MySQL usando chunks.
Esto soluciona el problema de que solo se importaban ~1,400 registros.

Uso:
    python import_to_mysql.py
"""

import math
import os
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────────
CSV_PATH   = Path(__file__).parent / "bankloan_data.csv"
TABLE_NAME = "bankloan_data"
CHUNK_SIZE = 5_000                 # registros por bloque

DB_CONFIG = {
    "user":     os.getenv("MYSQL_USER", "root"),
    "password": quote_plus(os.getenv("MYSQL_PASSWORD", "")),  # se lee del archivo .env
    "host":     "localhost",
    "port":     "3306",
    "db":       "credit",
}

# ── Leer CSV ───────────────────────────────────────────────────────────────────
print(f"📄 Leyendo {CSV_PATH}...")
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()            # quitar espacios en nombres
total = len(df)
print(f"   → {total:,} registros encontrados")

# ── Conexión ───────────────────────────────────────────────────────────────────
engine = create_engine(
    f"mysql+pymysql://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
    f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['db']}?charset=utf8mb4"
)

# ── Importar en chunks ────────────────────────────────────────────────────────
n_chunks = math.ceil(total / CHUNK_SIZE)
print(f"\n📤 Importando a MySQL en {n_chunks} chunks de {CHUNK_SIZE:,} registros...")

for i, start in enumerate(range(0, total, CHUNK_SIZE), 1):
    chunk = df.iloc[start : start + CHUNK_SIZE]
    chunk.to_sql(
        name      = TABLE_NAME,
        con       = engine,
        if_exists = "replace" if i == 1 else "append",  # crea tabla en primer chunk
        index     = False,
        chunksize = 1_000,   # sub-chunks internos de SQLAlchemy
        method    = "multi", # insert multi-row → más rápido
    )
    pct = (i / n_chunks) * 100
    print(f"   Chunk {i:>3}/{n_chunks}  ({pct:.0f}%)  — filas {start:,}–{start+len(chunk):,}")

# ── Verificar ──────────────────────────────────────────────────────────────────
with engine.connect() as conn:
    result = conn.execute(text(f"SELECT COUNT(*) FROM {TABLE_NAME}"))
    count_db = result.scalar()

print(f"\n✅ Importación completada")
print(f"   CSV:   {total:,} registros")
print(f"   MySQL: {count_db:,} registros")

if count_db == total:
    print("   ✔ Conteos coinciden — importación exitosa")
else:
    print(f"   ⚠ Diferencia de {total - count_db:,} registros — revisa duplicados o errores")
