import streamlit as st
import pickle
import pandas as pd
import numpy as np

# ===== Load Saved Files =====
with open('bank_model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

with open('education_map.pkl', 'rb') as file:
    education_map = pickle.load(file)

# ===== App Title =====
st.title("Bank Term Deposit Predictor")
st.write("Customer ki details daalo, pata karo wo Term Deposit lega ya nahi")

# ===== Input Form =====
age = st.number_input("Age", min_value=18, max_value=100, value=35)
education = st.selectbox("Education", ['primary', 'secondary', 'tertiary'])
default = st.selectbox("Has Credit Default?", ['no', 'yes'])
balance = st.number_input("Balance", value=1000)
housing = st.selectbox("Housing Loan?", ['no', 'yes'])
loan = st.selectbox("Personal Loan?", ['no', 'yes'])
day = st.number_input("Day of Month Contacted", min_value=1, max_value=31, value=15)
campaign = st.number_input("Number of Contacts (This Campaign)", min_value=1, value=1)
contact_before = st.selectbox("Contacted Before?", [0, 1])
job = st.selectbox("Job", ['management','technician','blue-collar','admin.','services',
                             'retired','self-employed','entrepreneur','unemployed',
                             'housemaid','student'])
marital = st.selectbox("Marital Status", ['married','single','divorced'])
contact = st.selectbox("Contact Type", ['cellular','telephone','unknown'])
month = st.selectbox("Month", ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'])

if st.button("Predict"):
    
    month_map = {'jan':1, 'feb':2, 'mar':3, 'apr':4, 'may':5, 'jun':6,
                 'jul':7, 'aug':8, 'sep':9, 'oct':10, 'nov':11, 'dec':12}
    month_num = month_map[month]
    month_sin = np.sin(2 * np.pi * month_num / 12)
    month_cos = np.cos(2 * np.pi * month_num / 12)
    
    raw_input = {
        'age': age,
        'education': education_map[education],
        'default': 1 if default == 'yes' else 0,
        'balance': balance,
        'housing': 1 if housing == 'yes' else 0,
        'loan': 1 if loan == 'yes' else 0,
        'day': day,
        'campaign': campaign,
        'Contact_before': contact_before,
        'job': job,
        'marital': marital,
        'contact': contact,
        'month_sin': month_sin,
        'month_cos': month_cos
    }
    
    input_df = pd.DataFrame([raw_input])
    input_df = pd.get_dummies(input_df, columns=['job', 'marital', 'contact'])
    
    training_columns = ['age', 'education', 'default', 'balance', 'housing', 'loan', 'day',
       'campaign', 'Contact_before', 'job_blue-collar',
       'job_entrepreneur', 'job_housemaid', 'job_management',
       'job_retired', 'job_self-employed', 'job_services', 'job_student',
       'job_technician', 'job_unemployed', 'marital_married',
       'marital_single', 'contact_telephone', 'contact_unkown_contact',
       'month_sin', 'month_cos']
    
    input_df = input_df.reindex(columns=training_columns, fill_value=0)
    
    num_cols = ['age', 'balance', 'campaign', 'day']
    input_df[num_cols] = scaler.transform(input_df[num_cols])
    
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)
    
    if prediction[0] == 1:
        st.success(f"✅ Customer Deposit Karega! (Confidence: {probability[0][1]*100:.2f}%)")
    else:
        st.error(f"❌ Customer Deposit Nahi Karega (Confidence: {probability[0][0]*100:.2f}%)")
