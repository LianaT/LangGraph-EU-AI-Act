import streamlit as st
from chatbot import app
from langchain_core.messages import AIMessage, HumanMessage

st.title("EU AI Act Compliance Assistant")

if 'message_history' not in st.session_state:
    st.session_state.message_history = [
        AIMessage(content="Hello! I'm your EU AI Act compliance assistant. I'll help analyze your AI system's risk classification and compliance requirements. Please describe your AI system.")
    ]

# Add a clear chat button
if st.sidebar.button("Clear Chat"):
    st.session_state.message_history = [
        AIMessage(content="Hello! I'm your EU AI Act compliance assistant. I'll help analyze your AI system's risk classification and compliance requirements. Please describe your AI system.")
    ]
    st.rerun()

# Chat interface
user_input = st.chat_input("Describe your AI system for risk classification...")

if user_input:
    st.session_state.message_history.append(HumanMessage(content=user_input))
    
    response = app.invoke({
        'messages': st.session_state.message_history
    })
    
    st.session_state.message_history = response['messages']

# Displays chat history
for message in st.session_state.message_history:
    if isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)
    else:
        with st.chat_message("user"):
            st.markdown(message.content)

# Displays current state (useful for debugging)
if st.sidebar.checkbox("Show Chat State"):
    st.sidebar.write("Current Message History:")
    for msg in st.session_state.message_history:
        st.sidebar.write(f"Role: {msg.__class__.__name__}, Content: {msg.content[:50]}...")