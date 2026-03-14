import pandas as pd
import streamlit as st
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_groq import ChatGroq # Use Groq instead of Ollama
import os
from dotenv import load_dotenv
load_dotenv()

# Initialize session state variables at the TOP
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "df" not in st.session_state:
    st.session_state.df = None

# Streamlit web app configuration
st.set_page_config(
    page_title="Groq DF Chat",
    page_icon="💬",
    layout="centered"
)

def read_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file)



st.title("🤖 DataFrame ChatBot - Groq")

# File upload widget
uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])

if uploaded_file:
    st.session_state.df = read_data(uploaded_file)
    st.write("DataFrame Preview:")
    st.dataframe(st.session_state.df.head())

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input field
user_prompt = st.chat_input("Ask Groq about your data...")

if user_prompt:
    if st.session_state.df is not None:
        st.chat_message("user").markdown(user_prompt)
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})

        # Initialize Groq LLM
        # Replace with your API key or ensure GROQ_API_KEY is in your environment
        llm = ChatGroq(
            model="llama-3.3-70b-versatile", 
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY")
        )

        # Create Agent with 'tool-calling' for Groq compatibility
        pandas_df_agent = create_pandas_dataframe_agent(
            llm,
            st.session_state.df,
            verbose=True,
            agent_type="tool-calling", # 'tool-calling' replaces 'OPENAI_FUNCTIONS'
            allow_dangerous_code=True
        )

        # Groq agents work best with a simple 'input' key for data tasks
        response = pandas_df_agent.invoke({"input": user_prompt})
        assistant_response = response["output"]

        st.session_state.chat_history.append({"role": "assistant", "content": assistant_response})

        with st.chat_message("assistant"):
            st.markdown(assistant_response)
    else:
        st.warning("Please upload a file first!")
