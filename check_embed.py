from app.core.db import connect
conn = connect()
rows = conn.execute('SELECT id, document_id, embed_model FROM chunks WHERE document_id = 22').fetchall()
print('Chunks for doc 22:', len(rows))
for r in rows[:5]:
    print(r)
unembedded = conn.execute("SELECT COUNT(*) FROM chunks WHERE embed_model IS NULL OR embed_model = ''").fetchone()[0]
print('Unembedded chunks total:', unembedded)
conn.close()
