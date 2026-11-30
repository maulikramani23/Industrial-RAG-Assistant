
import streamlit as st
import requests


# FastAPI backend URL
API_URL = "http://127.0.0.1:8000/ask"


# Page configuration
st.set_page_config(
    page_title="Industrial RAG Assistant",
    page_icon="🏭",
    layout="wide"
)


# Application title
st.title("🏭 Industrial RAG Assistant")

st.write(
    "Ask questions about industrial automation, "
    "PLC programming and technical documentation."
)


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
question = st.chat_input(
    "Ask a technical question..."
)


# Process new question
if question:

    # Display user question
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching technical documents and generating answer..."
        ):

            try:

                response = requests.post(
                    API_URL,
                    json={"question": question},
                    timeout=300
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]

                st.markdown(answer)

                # Display source documents
                with st.expander("📚 Retrieved PDF Sources"):

                    for source in result["sources"]:

                        st.write(
                            f"**Document:** {source['source']}"
                        )

                        st.write(
                            f"**PDF Page:** {source['page']}"
                        )

                        st.write(
                            f"**Chunk:** {source['chunk_index']}"
                        )

                        st.divider()

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to FastAPI. "
                    "Please make sure the backend server is running."
                )

            except requests.exceptions.Timeout:

                st.error(
                    "The request timed out. "
                    "Please try again."
                )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"API request failed: {error}"
                )

            except (KeyError, ValueError) as error:

                st.error(
                    f"Unexpected API response: {error}"
                )
