import streamlit as st
from langchain_groq import ChatGroq
from langchain_experimental.agents.agent_toolkits import create_csv_agent
from dotenv import load_dotenv
import os
import pandas as pd
import tempfile

load_dotenv()

st.title("💬 Chat with your CSV")
st.write("Upload any CSV file and ask questions in plain English!")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_file = st.file_uploader("Upload your CSV", type=["csv"])

if uploaded_file is not None:
    df_small = pd.read_csv(uploaded_file).head(500)

    st.write("### 📊 Data Preview")
    st.dataframe(df_small.head())
    st.write(f"Loaded {len(df_small)} rows")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv", mode='w', encoding='utf-8') as tmp:
        df_small.to_csv(tmp, index=False)
        tmp_path = tmp.name

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    )

    agent = create_csv_agent(
        llm,
        tmp_path,
        verbose=True,
        agent_type="zero-shot-react-description",
        allow_dangerous_code=True
    )

    st.write("---")
    st.write("### 💬 Ask a Question")
    st.write("💡 Try: *Which location has the most restaurants?* or *What is the average rating?*")

    question = st.text_input("Type your question here:")

    if question:
        with st.spinner("Thinking..."):
            response = agent.invoke(question)
            answer = response["output"]
            st.session_state.chat_history.append({
                "question": question,
                "answer": answer
            })

    if st.session_state.chat_history:
        st.write("---")
        st.write("### 📜 Chat History")
        for chat in reversed(st.session_state.chat_history):
            st.success(f"🙋 {chat['question']}")
            st.info(f"🤖 {chat['answer']}")
            st.write("---")