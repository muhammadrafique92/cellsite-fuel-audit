import streamlit as st
import pandas as pd
from data_pipeline import load_data, snap_and_aggregate, verify_fuel_entries
from rag_engine import build_index, retrieve, generate_audit_with_groq
import os

st.set_page_config(page_title='Cell Site Smart Auditor (Groq)', layout='wide')
st.title('📡 Cell Site Smart Auditor — Groq-enabled')

st.sidebar.header('Upload (or use sample_data/)')
fuel_sites_file = st.sidebar.file_uploader('fuel_sites.csv (merged site+fuel)', type=['csv'])
gps_file = st.sidebar.file_uploader('vehicle_gps_logs.csv', type=['csv'])
alarms_file = st.sidebar.file_uploader('alarm_logs.csv (optional)', type=['csv'])

use_sample = st.sidebar.checkbox('Use sample data (included)', value=True)

if use_sample:
    fuel_sites_path = 'sample_data/fuel_sites.csv'
    gps_path = 'sample_data/vehicle_gps_logs.csv'
    alarms_path = 'sample_data/alarm_logs.csv'
else:
    fuel_sites_path = 'fuel_sites.csv' if fuel_sites_file else None
    gps_path = 'vehicle_gps_logs.csv' if gps_file else None
    alarms_path = 'alarm_logs.csv' if alarms_file else None
    if fuel_sites_file:
        with open('fuel_sites.csv','wb') as f: f.write(fuel_sites_file.getbuffer())
    if gps_file:
        with open('vehicle_gps_logs.csv','wb') as f: f.write(gps_file.getbuffer())
    if alarms_file:
        with open('alarm_logs.csv','wb') as f: f.write(alarms_file.getbuffer())

if st.button('Run verification pipeline'):
    try:
        fuel_sites, gps, alarms = load_data(fuel_sites_path, gps_path, alarms_path)
        gps, visits = snap_and_aggregate(fuel_sites, gps)
        results = verify_fuel_entries(fuel_sites, gps, visits)
        df = pd.DataFrame(results)
        st.success('Verification finished — results below')
        st.dataframe(df)
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button('Download report CSV', csv, 'visit_verification_report.csv', 'text/csv')
    except Exception as e:
        st.error(str(e))

st.header('RAG + Groq Audit Generator (optional)')
question = st.text_input('Ask an audit question (e.g., Did vehicle V123 visit SITE_001 on 2025-09-15?)')
if st.button('Generate audit via Groq'):
    try:
        fuel_sites, gps, alarms = load_data('sample_data/fuel_sites.csv','sample_data/vehicle_gps_logs.csv','sample_data/alarm_logs.csv')
        _, visits = snap_and_aggregate(fuel_sites, gps)
        build_index(fuel_sites, visits, alarms)
        docs = retrieve(question, topk=5)
        if 'GROQ_API_KEY' in st.secrets:
            os.environ['GROQ_API_KEY'] = st.secrets['GROQ_API_KEY']
        audit = generate_audit_with_groq(docs, question)
        st.subheader('Audit Result (Groq)')
        st.write(audit)
    except Exception as e:
        st.error(str(e))

st.markdown('---')
st.info('Set your GROQ API key in Streamlit Secrets as `GROQ_API_KEY` before using Groq generation.')