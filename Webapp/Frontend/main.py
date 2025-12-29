import streamlit as st
import requests

backend_uri = "http://localhost:8000"


def upload_images(file):
    files = []
    files.append(("files", (file.name, file.getvalue(), file.type)))
    r = requests.post(f"{backend_uri}/upload_image", files=files).json()
    return r["id"]


st.set_page_config(page_title="Medical Visual Question Answering System")


def get_answer(id, question):
    r = requests.get(
        f"{backend_uri}/process_question", params={"id": id, "question": question}
    ).json()
    return r["output"]


st.markdown(
    "<h1 style='text-align: center;'>Medical Visual Question Answering System Using BLIP-2</h1>",
    unsafe_allow_html=True,
)

img = st.file_uploader(label="Image", type=["jpg", "jpeg", "png"], key=1)
question = None
if img:
    question = st.text_input(label="Enter your question")

if question:
    id = upload_images(img)
    out = get_answer(id, question)
    st.write(out)
