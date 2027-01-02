from utils.prediction import load_trained_model, predict_image
import streamlit as st
import tempfile
import pandas as pd

from pathlib import Path
from PIL import Image

from utils.prediction import (
    load_trained_model,
    predict_image
)

from utils.preprocessing import preprocess_image

st.set_page_config(
    page_title="Smart Healthcare Information Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)
@st.cache_resource(max_entries=1)
def get_trained_model(model_name):
    return load_trained_model(model_name)


@st.cache_resource
def get_healthcare_chatbot():
    from rag.chatbot import HealthcareChatbot
    return HealthcareChatbot()

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Chest X-ray Analysis",
        "Model Performance",
        "AI Healthcare Chatbot"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "M.Tech Data Science Research Project"
)

if page == "Home":

    st.title("🏥 Smart Healthcare Information Assistant")

    st.subheader(
        "AI-Powered Healthcare Information and Analysis"
    )

    st.write("""
    This application combines Vision Transformer models
    and Retrieval-Augmented Generation (RAG) with a
    Large Language Model (LLM) to support healthcare
    information retrieval and chest X-ray research.
    """)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Trained Models", "4")
    col2.metric("Dataset Images", "12,000")
    col3.metric("Best Test Accuracy", "80.72%")
    col4.metric("AI Technology", "RAG + LLM")

    st.divider()

    st.header("Application Features")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🩻 Chest X-ray Analysis")

        st.write("""
        Upload chest X-ray images and explore research
        classification results using four trained
        Vision Transformer models.
        """)

        st.subheader("📊 Model Performance")

        st.write("""
        Compare accuracy, precision, recall, F1-score,
        ROC-AUC and confusion matrices.
        """)

    with col2:

        st.subheader("🤖 AI Healthcare Chatbot")

        st.write("""
        Ask general healthcare questions using a
        RAG-based chatbot powered by FLAN-T5.
        """)

        st.subheader("📚 Healthcare Knowledge Base")

        st.write("""
        Retrieve information from healthcare sources
        including WHO, NHLBI and MedlinePlus.
        """)

    st.divider()

    st.warning(
        "This application is intended for educational "
        "and research purposes only. It is not a "
        "medical diagnostic tool."
    )

elif page == "Chest X-ray Analysis":

    st.title("🩻 Chest X-ray Analysis")

    st.write("""
    Upload a research chest X-ray image and select
    a trained Vision Transformer model.
    """)

    st.warning(
        "For educational research only. "
        "Do not use this application for medical diagnosis. "
        "Use only de-identified research images."
    )

    model_options = {
        "Vision Transformer (ViT)": "ViT",
        "Data-efficient Transformer (DeiT)": "DeiT",
        "Swin Transformer": "Swin",
        "MobileViT": "MobileViT"
    }

    selected_model = st.selectbox(
        "Select Classification Model",
        list(model_options.keys()),
        index=3
    )

    uploaded_file = st.file_uploader(
        "Upload Chest X-ray Image",
        type=["png", "jpg", "jpeg", "dcm"]
    )

    if uploaded_file is not None:

        temp_path = None

        try:

            suffix = Path(
                uploaded_file.name
            ).suffix.lower()

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getvalue()
                )

                temp_path = Path(temp_file.name)

            if suffix == ".dcm":

                image = preprocess_image(temp_path)

            else:

                with Image.open(temp_path) as img:

                    image = img.convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Uploaded Image")

                st.image(
                    image,
                    caption="Chest X-ray Preview",
                    width=350
                )

            with col2:

                st.subheader("Selected Model")

                st.info(selected_model)

                if st.button(
                    "Analyze Chest X-ray",
                    type="primary"
                ):

                    with st.spinner(
                        "Analyzing image..."
                    ):

                        model = get_trained_model(
                            model_options[selected_model]
                        )

                        result = predict_image(
                            temp_path,
                            model
                        )

                    st.subheader(
                        "Research Classification Result"
                    )

                    st.metric(
                        "Predicted Class",
                        result["prediction"]
                    )

                    st.metric(
                        "Model Score",
                        f"{result['confidence']:.2f}%"
                    )

                    st.subheader(
                        "Class Score Distribution"
                    )

                    score_df = pd.DataFrame({
                        "Class": [
                            "Non-Pneumonia",
                            "Pneumonia"
                        ],
                        "Score (%)": [
                            result[
                                "non_pneumonia_probability"
                            ],
                            result[
                                "pneumonia_probability"
                            ]
                        ]
                    })

                    st.bar_chart(
                        score_df.set_index("Class")
                    )

                    st.caption(
                        "These are uncalibrated model "
                        "scores, not clinical probabilities."
                    )

                    st.warning(
                        "This result cannot confirm or "
                        "rule out pneumonia."
                    )

        except Exception as error:

            st.error(
                f"Unable to process image: {error}"
            )

        finally:

            if temp_path is not None:

                temp_path.unlink(missing_ok=True)

    else:

        st.info(
            "Please upload a chest X-ray image "
            "to begin research analysis."
        )

elif page == "Model Performance":

    st.title("📊 Model Performance Dashboard")

    st.write("""
    Comparative performance analysis of four Vision
    Transformer models for pneumonia classification.
    """)

    results_dir = Path(__file__).resolve().parent / "results"

    comparison_file = results_dir / "model_comparison.csv"

    if comparison_file.exists():

        df = pd.read_csv(comparison_file)

        st.header("Best Model Performance")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Best Accuracy",
            "80.72%",
            "MobileViT",
            delta_color="off"
        )

        col2.metric(
            "Best Precision",
            "82.06%",
            "DeiT",
            delta_color="off"
        )

        col3.metric(
            "Best Recall",
            "87.78%",
            "ViT",
            delta_color="off"
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Best F1-Score",
            "81.73%",
            "MobileViT",
            delta_color="off"
        )

        col5.metric(
            "Best ROC-AUC",
            "89.15%",
            "MobileViT",
            delta_color="off"
        )

        col6.metric(
            "Test Dataset",
            "1,800 Images"
        )

        st.divider()

        st.header("Model Comparison Table")

        st.dataframe(
            df.round(2),
            hide_index=True
        )

        st.download_button(
            label="Download Model Comparison CSV",
            data=comparison_file.read_bytes(),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

        st.divider()

        st.header("Performance Visualizations")

        graph_options = {
            "Overall Performance Comparison":
                "performance_comparison.png",

            "Accuracy Comparison":
                "accuracy_comparison.png",

            "Confusion Matrices":
                "confusion_matrices.png",

            "ROC Curves":
                "roc_curves.png",

            "Training and Validation Accuracy":
                "accuracy_curves.png",

            "Training and Validation Loss":
                "loss_curves.png"
        }

        selected_graph = st.selectbox(
            "Select Performance Visualization",
            list(graph_options.keys())
        )

        graph_path = results_dir / graph_options[
            selected_graph
        ]

        if graph_path.exists():

            st.image(
                str(graph_path),
                caption=selected_graph
            )

            st.download_button(
                label="Download Graph",
                data=graph_path.read_bytes(),
                file_name=graph_path.name,
                mime="image/png"
            )

        else:

            st.warning("Selected graph is unavailable.")

        st.divider()

        st.header("Dataset Distribution")

        col1, col2, col3 = st.columns(3)

        col1.metric("Training Images", "8,400")
        col2.metric("Validation Images", "1,800")
        col3.metric("Testing Images", "1,800")

        split_df = pd.DataFrame({
            "Dataset": [
                "Training",
                "Validation",
                "Testing"
            ],
            "Images": [
                8400,
                1800,
                1800
            ]
        })

        st.bar_chart(
            split_df.set_index("Dataset")
        )

        st.info("""
        MobileViT achieved the highest accuracy,
        F1-score and ROC-AUC among the four evaluated
        models on our selected test dataset.
        """)

        st.warning("""
        These results are experimental and are based
        on a balanced RSNA research dataset.
        They do not establish clinical effectiveness.
        """)

    else:

        st.error(
            "Model comparison CSV file not found."
        )

elif page == "AI Healthcare Chatbot":

    st.title("🤖 AI Healthcare Chatbot")

    st.write("""
    Ask general educational questions about pneumonia,
    its symptoms, causes, treatment and chest X-rays.
    """)

    st.warning(
        "For educational purposes only. "
        "AI-generated answers may be incomplete or incorrect. "
        "Do not enter personal medical information. "
        "Do not use this chatbot for diagnosis or treatment. "
        "For urgent symptoms, seek medical care."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Language Model", "FLAN-T5")
    col2.metric("Vector Database", "FAISS")
    col3.metric("Knowledge Sources", "6")

    with st.expander("Example Questions"):

        st.write("""
        - What is pneumonia?
        - What are the symptoms of pneumonia?
        - What causes pneumonia?
        - How is pneumonia treated?
        - What is a chest X-ray?
        """)

    st.divider()

    if "healthcare_messages" not in st.session_state:

        st.session_state.healthcare_messages = []

    if st.button("Clear Chat"):

        st.session_state.healthcare_messages = []
        st.rerun()

    for message in st.session_state.healthcare_messages:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if message.get("sources"):

                with st.expander("Retrieved Sources"):

                    for source in message["sources"]:

                        st.markdown(
                            f"- [{source['title']}]"
                            f"({source['url']}) "
                            f"— {source['source']}"
                        )

    question = st.chat_input(
        "Ask a general healthcare question...",
        max_chars=500
    )

    if question:

        st.session_state.healthcare_messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.write(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Retrieving information and generating answer..."
                ):

                    chatbot = get_healthcare_chatbot()

                    result = chatbot.ask(question)

                st.write(result["answer"])

                if result["sources"]:

                    with st.expander(
                        "Retrieved Sources",
                        expanded=True
                    ):

                        for source in result["sources"]:

                            st.markdown(
                                f"- [{source['title']}]"
                                f"({source['url']}) "
                                f"— {source['source']}"
                            )

                st.caption(
                    "Retrieved sources may not support "
                    "every generated statement."
                )

                st.session_state.healthcare_messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"]
                })

            except Exception as error:

                st.error(
                    f"Chatbot error: {error}"
                )