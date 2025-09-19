import faiss, pickle, numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
import os

MODEL_NAME = 'all-MiniLM-L6-v2'
INDEX_FILE = 'site_index.faiss'
META_FILE = 'site_meta.pkl'

_model = None
def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def build_index(fuel_sites_df, visits_df, alarms_df=None, index_path=INDEX_FILE, meta_path=META_FILE):
    model = _get_model()
    docs = []
    ids = []
    grouped_sites = fuel_sites_df.drop_duplicates('site_id')
    for _, s in grouped_sites.iterrows():
        parts = [f"Site {s['site_id']} (type:{s.get('site_type','')}). Coordinates: {s['latitude']},{s['longitude']}." ]
        sv = visits_df[visits_df['site_id']==s['site_id']].sort_values('first_time',ascending=False).head(10)
        if not sv.empty:
            parts.append('Recent visits:')
            for _, v in sv.iterrows():
                parts.append(f"- {v['vehicle_id']} on {v['date']} ({v['points_count']} gps pts)")
        fv = fuel_sites_df[fuel_sites_df['site_id']==s['site_id']].sort_values('fueling_date',ascending=False).head(10)
        if not fv.empty:
            parts.append('Recent fueling records:')
            for _, f in fv.iterrows():
                parts.append(f"- Vehicle {f['vehicle_id']} on {f['fueling_date']} liters:{f.get('liters_fueled','')}")
        if alarms_df is not None and not alarms_df.empty:
            al = alarms_df[alarms_df['site_id']==s['site_id']].sort_values('timestamp',ascending=False).head(5)
            if not al.empty:
                parts.append('Recent alarms:')
                for _, a in al.iterrows():
                    parts.append(f"- {a['timestamp']}: {a.get('alarm_type','')} {a.get('severity','')}")
        doc = '\n'.join(parts)
        docs.append(doc)
        ids.append(s['site_id'])

    embeddings = model.encode(docs, show_progress_bar=True)
    emb = np.array(embeddings).astype('float32')
    dim = emb.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(emb)
    faiss.write_index(index, index_path)
    with open(meta_path,'wb') as f:
        pickle.dump({'site_ids':ids,'docs':docs}, f)
    print('✅ Built FAISS index.')

def retrieve(query, topk=5, index_path=INDEX_FILE, meta_path=META_FILE):
    model = _get_model()
    index = faiss.read_index(index_path)
    meta = pickle.load(open(meta_path,'rb'))
    q_emb = model.encode([query]).astype('float32')
    D,I = index.search(q_emb, topk)
    return [meta['docs'][i] for i in I[0]]

def generate_audit_with_groq(context_docs, question, groq_api_key_env='GROQ_API_KEY'):
    api_key = os.getenv(groq_api_key_env)
    if not api_key:
        raise ValueError('GROQ_API_KEY not set in environment variables. Set it or use st.secrets in Streamlit.')
    client = Groq(api_key=api_key)
    context = "\n---\n".join(context_docs)
    messages = [
        {"role":"system","content":"You are an auditor assistant for telecom cell sites. Use the context to answer concisely."},
        {"role":"user","content":f"CONTEXT:\n{context}\n\nQUESTION: {question}\nProvide: 1) Short verdict (Genuine / Suspicious / Fake), 2) Reasons, 3) Suggested next steps."}
    ]
    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.2,
        max_completion_tokens=512,
        top_p=1,
        stream=False
    )
    return completion.choices[0].message.content

if __name__ == '__main__':
    print('rag_engine: import build_index, retrieve, generate_audit_with_groq')