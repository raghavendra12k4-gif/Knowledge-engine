from app.core.db import connect
conn = connect()
class_rows = conn.execute("SELECT id, text FROM chunks WHERE document_id = 22 AND text LIKE '%class%'").fetchall()
print('Class-related chunks in doc 22:', len(class_rows))
for r in class_rows:
    print('id:', r['id'], 'text:', r['text'][:300])
    print('---')
conn.close()
