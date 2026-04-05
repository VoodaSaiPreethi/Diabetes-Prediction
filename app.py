import streamlit as st
import joblib
import numpy as np
from tavily import TavilyClient
import plotly.graph_objects as go
import pandas as pd

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Diabetes Risk Predictor", layout="wide")

# =========================
# LOAD MODEL
# =========================
model = joblib.load("best_model.pkl")

# =========================
# TAVILY API KEY
# =========================
client = TavilyClient(api_key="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")

# =========================
# CUSTOM CSS FOR BETTER UI
# =========================
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 2rem;
    }
    .parameter-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .parameter-title {
        font-weight: bold;
        color: #2c3e50;
        font-size: 1.1rem;
    }
    .parameter-value {
        font-size: 1.3rem;
        font-weight: bold;
        color: #e74c3c;
    }
    .info-text {
        color: #7f8c8d;
        font-size: 0.9rem;
    }
    
    /* Fix for chat input visibility */
    .stTextInput input {
        background-color: white !important;
        color: #1e1e1e !important;
        border: 2px solid #4CAF50 !important;
        border-radius: 8px !important;
        padding: 12px !important;
        font-size: 16px !important;
    }
    
    .stTextInput input:focus {
        border-color: #2196F3 !important;
        box-shadow: 0 0 5px rgba(33, 150, 243, 0.5) !important;
    }
    
    .stTextInput input::placeholder {
        color: #999999 !important;
        font-style: italic;
    }
    
    /* Chat message styling */
    .chat-message-user {
        background-color: #e3f2fd;
        padding: 12px;
        border-radius: 12px;
        margin: 8px 0;
        border-left: 4px solid #2196F3;
    }
    
    .chat-message-bot {
        background-color: #f5f5f5;
        padding: 12px;
        border-radius: 12px;
        margin: 8px 0;
        border-left: 4px solid #4CAF50;
    }
    
    /* Button styling */
    .stButton button {
        background-color: #4CAF50;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 24px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton button:hover {
        background-color: #45a049;
        transform: translateY(-2px);
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }
    
    /* Chat container styling */
    .chat-container {
        background-color: #fafafa;
        border-radius: 12px;
        padding: 16px;
        max-height: 400px;
        overflow-y: auto;
        border: 1px solid #e0e0e0;
    }
    </style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
st.markdown('<div class="main-header">🏥 Diabetes Risk Predictor</div>', unsafe_allow_html=True)

# Create two columns for layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📊 Patient Health Parameters")
    
    # Pregnancies Section
    with st.expander("1. Pregnancies", expanded=True):
        preg = st.number_input("Number of Pregnancies", 0, 20, value=2, key="preg")
        st.markdown('<p class="info-text">† Insulin levels affect pregnancy outcomes</p>', unsafe_allow_html=True)
        
        insulin_val = st.number_input("Insulin (μU/mL)", 0, 900, value=120, key="insulin_preg")
        glucose_val = st.number_input("Glucose (mg/dL)", 0, 300, value=120, key="glucose_preg")
        bmi_val = st.number_input("BMI (kg/m²)", 0.0, 70.0, value=25.0, key="bmi_preg")
    
    # Blood Pressure Section
    with st.expander("2. Blood Pressure (mmHg)", expanded=True):
        bp = st.number_input("Blood Pressure", 0, 200, value=120, key="bp")
    
    # Skin Thickness Section
    with st.expander("3. Skin Thickness (mm)", expanded=True):
        skin = st.number_input("Skin Thickness", 0, 100, value=20, key="skin")
    
    # Diabetes Pedigree Function
    with st.expander("4. Diabetes Pedigree Function", expanded=True):
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, value=0.30, step=0.01, key="dpf")
    
    # Age Section
    with st.expander("5. Age (years)", expanded=True):
        age = st.number_input("Age", 1, 120, value=30, key="age")

with col2:
    st.markdown("### 📋 Current Values Summary")
    
    # Create a summary dataframe
    summary_data = {
        "Parameter": ["Pregnancies", "Insulin (μU/mL)", "Glucose (mg/dL)", "BMI (kg/m²)", 
                      "Blood Pressure (mmHg)", "Skin Thickness (mm)", 
                      "Diabetes Pedigree Function", "Age (years)"],
        "Value": [preg, insulin_val, glucose_val, bmi_val, bp, skin, dpf, age],
        "Normal Range": ["0-20", "16-166", "70-140", "18.5-24.9", 
                         "90-120", "10-40", "0.0-0.5", "1-120"]
    }
    
    df_summary = pd.DataFrame(summary_data)
    st.dataframe(df_summary, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    st.markdown("### ⚠️ Note")
    st.info("This is not medical advice. Please consult a doctor for proper diagnosis.")

# =========================
# GENERATE RESULT BUTTON
# =========================
st.markdown("---")
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
with col_btn2:
    generate_btn = st.button("🔍 Generate Result", use_container_width=True, type="primary")

if generate_btn:
    # Prepare data for prediction (using all values from the UI)
    data = np.array([[preg, glucose_val, bp, skin, insulin_val, bmi_val, dpf, age]])
    
    pred = model.predict(data)[0]
    prob = model.predict_proba(data)[0][1]
    
    # =========================
    # RESULTS SECTION
    # =========================
    st.markdown("---")
    st.markdown("## 📈 Prediction Results")
    
    col_res1, col_res2 = st.columns([1, 1])
    
    with col_res1:
        if pred == 1:
            st.error("### ⚠️ HIGH RISK of Diabetes")
            st.markdown(f"**Risk Probability:** {prob*100:.1f}%")
        else:
            st.success("### ✅ LOW RISK of Diabetes")
            st.markdown(f"**Risk Probability:** {prob*100:.1f}%")
    
    with col_res2:
        # Gauge Chart
        risk_percent = prob * 100
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_percent,
            title={'text': "Risk Level", 'font': {'size': 16}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': "#2c3e50", 'thickness': 0.3},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 30], 'color': '#27ae60'},
                    {'range': [30, 70], 'color': '#f39c12'},
                    {'range': [70, 100], 'color': '#e74c3c'}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': risk_percent
                }
            }
        ))
        fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
    
    # =========================
    # TAVILY QUERY FOR SUGGESTIONS
    # =========================
    query = f"""
    Diabetes advice for person with:
    - Age: {age} years
    - BMI: {bmi_val}
    - Glucose: {glucose_val} mg/dL
    - Blood Pressure: {bp} mmHg
    Provide specific diet, exercise, and lifestyle recommendations.
    """
    
    try:
        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=2
        )
        
        text = response["results"][0]["content"]
        
        st.markdown("---")
        st.markdown("## 💡 Personalized Recommendations")
        
        # Display recommendations in columns
        col_rec1, col_rec2 = st.columns(2)
        
        with col_rec1:
            st.markdown("### 🥗 Diet Recommendations")
            st.write(text[:500] + "...")
            
            st.markdown("### 🏃 Exercise Plan")
            st.markdown("""
            - **Cardio:** 30 minutes walking or cycling, 5 days/week
            - **Strength:** 2-3 sessions per week
            - **Flexibility:** Daily stretching
            - **Target heart rate:** 50-70% of maximum
            """)
        
        with col_rec2:
            st.markdown("### 🩺 Medical Monitoring")
            st.markdown(f"""
            - **HbA1c Test:** Every 3-6 months
            - **Blood Glucose:** Daily monitoring recommended
            - **Blood Pressure:** Check weekly
            - **Lipid Profile:** Annually
            """)
            
            st.markdown("### ⚡ Emergency Signs")
            st.markdown("""
            Seek immediate medical help if you experience:
            - Extreme thirst and frequent urination
            - Blurred vision
            - Numbness in hands/feet
            - Unexplained weight loss
            - Persistent fatigue
            """)
    
    except Exception as e:
        st.warning("Unable to fetch personalized recommendations. Showing general advice instead.")
        st.markdown("### 🥗 General Diet & Exercise Guidelines")
        st.markdown("""
        - Eat balanced meals with complex carbohydrates
        - Limit sugary drinks and processed foods
        - Exercise for at least 30 minutes daily
        - Maintain healthy weight
        - Regular blood glucose monitoring
        """)
    
    st.markdown("---")
    st.markdown("### 📞 When to Consult a Doctor")
    st.warning("""
    **Consult a healthcare provider immediately if:**
    - Your blood glucose is consistently above 180 mg/dL
    - You experience symptoms like excessive thirst, frequent urination, or fatigue
    - You have unexplained weight changes
    - Before starting any new exercise or diet program
    """)

# =========================
# CHATBOT SECTION - IMPROVED VISIBILITY
# =========================
st.markdown("---")
st.markdown("## 💬 Ask Health Questions")

# Initialize session state for chat if not exists
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Create a container for the chat input with better visibility
st.markdown("### 📝 Type your question below:")
st.markdown("*Ask about diabetes, diet, exercise, medications, or prevention strategies*")

# Use form for better input handling
with st.form(key="chat_form", clear_on_submit=True):
    col_input, col_button = st.columns([4, 1])
    
    with col_input:
        user_input = st.text_input(
            "",  # Empty label for cleaner look
            placeholder="💬 Type your health question here... (e.g., How do I prevent diabetes?)",
            key="chat_input_field",
            label_visibility="collapsed"
        )
    
    with col_button:
        submit_button = st.form_submit_button("Send 💬", use_container_width=True)
    
    if submit_button and user_input.strip():
        # Add user message
        st.session_state.chat_history.append(("You", user_input.strip()))
        
        # Query Tavily for response
        chat_query = f"Diabetes health advice for: {user_input}. Provide clear, practical, and concise information."
        
        try:
            response = client.search(
                query=chat_query,
                search_depth="basic",
                max_results=1
            )
            reply = response["results"][0]["content"]
        except Exception as e:
            reply = "I'm having trouble connecting to my knowledge base. Here's some general advice:\n\n- Maintain a healthy weight through balanced diet and exercise\n- Monitor your blood sugar levels regularly\n- Stay physically active with at least 30 minutes of exercise daily\n- Consult a healthcare provider for personalized advice"
        
        st.session_state.chat_history.append(("Assistant", reply))

# Display chat history with improved styling
if st.session_state.chat_history:
    st.markdown("### 💬 Conversation")
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    for role, msg in st.session_state.chat_history[-10:]:  # Show last 10 messages
        if role == "You":
            st.markdown(f'<div class="chat-message-user">🧑 <strong>You:</strong><br>{msg}</div>', unsafe_allow_html=True)
        else:
            # Format the message for better readability
            formatted_msg = msg.replace('\n', '<br>')
            st.markdown(f'<div class="chat-message-bot">🤖 <strong>Assistant:</strong><br>{formatted_msg}</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
else:
    st.info("💡 **Example questions you can ask:**\n- How can I lower my blood sugar naturally?\n- What foods should I avoid with diabetes?\n- How much exercise do I need?\n- What are the symptoms of high blood sugar?\n- How do I prevent type 2 diabetes?")

# Add a clear chat button
if st.session_state.chat_history:
    col_clear1, col_clear2, col_clear3 = st.columns([1, 1, 1])
    with col_clear2:
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

# =========================
# FINAL DISCLAIMER
# =========================
st.markdown("---")
st.caption("⚠️ **Medical Disclaimer:** This tool provides predictions and information for educational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.")