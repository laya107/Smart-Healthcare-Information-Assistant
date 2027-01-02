# Smart Healthcare Information Assistant

## 1. Project Overview

The Smart Healthcare Information Assistant is an AI-powered research application that integrates deep learning, computer vision, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs) to support healthcare information accessibility.

The system analyzes chest X-ray images using four Vision Transformer architectures to classify images into Pneumonia and Non-Pneumonia categories. It also provides an interactive healthcare chatbot that generates educational answers using information retrieved from trusted healthcare resources.

The application is developed using Streamlit and provides an interactive interface for image classification, model performance comparison, and healthcare information retrieval.

**This project is intended exclusively for educational and research purposes and is not a clinical diagnostic tool.**

## 2. Problem Statement

Traditional chest X-ray interpretation requires medical expertise, while accessing reliable healthcare information can be challenging. Conventional information retrieval systems may also provide incomplete or irrelevant information.

This project investigates the effectiveness of Vision Transformer architectures for pneumonia classification and integrates a RAG-based healthcare chatbot to provide relevant educational information from trusted sources within a unified application.

## 3. Project Objectives

- Develop an AI-based chest X-ray classification system.
- Classify chest X-ray images into Pneumonia and Non-Pneumonia categories.
- Implement and compare four Vision Transformer architectures.
- Evaluate models using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.
- Develop a healthcare knowledge base using trusted medical resources.
- Integrate FAISS-based retrieval with a Large Language Model.
- Develop an interactive Streamlit application.
- Analyze the capabilities and limitations of the proposed system.

## 4. System Architecture

### Module 1: Chest X-ray Classification

```text
RSNA Chest X-ray Dataset
          |
          v
Data Cleaning and Preprocessing
          |
          v
Balanced Dataset Creation
          |
          v
Training, Validation and Testing Split
          |
          v
Vision Transformer Models
  |       |       |       |
 ViT     DeiT    Swin   MobileViT
          |
          v
Model Evaluation and Comparison
          |
          v
Streamlit Classification Interface
```

### Module 2: Healthcare RAG Chatbot

```text
Trusted Healthcare Sources
          |
          v
Document Collection and Cleaning
          |
          v
Text Chunking
          |
          v
Sentence Transformer Embeddings
          |
          v
FAISS Vector Database
          |
          v
User Question and Similarity Search
          |
          v
Relevant Context Retrieval
          |
          v
FLAN-T5 Language Model
          |
          v
Generated Answer and Retrieved Sources
```

## 5. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Vision Transformers | timm |
| Image Processing | OpenCV, Pillow, Pydicom |
| Data Processing | Pandas, NumPy |
| Machine Learning Evaluation | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn |
| Language Model | Google FLAN-T5 Base |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| RAG Framework | LangChain |
| NLP Framework | Hugging Face Transformers |
| User Interface | Streamlit |
| Development Environment | VS Code, Kaggle |
| Version Control | Git and GitHub |

## 6. Dataset Description

The project uses the RSNA Pneumonia Detection Challenge dataset available on Kaggle.

Dataset Link:

https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data

### Original Dataset

| Parameter | Count |
|---|---:|
| Labelled chest X-ray images | 26,684 |
| Pneumonia-positive images | 6,012 |
| Pneumonia-negative images | 20,672 |
| Original unlabelled test images | 3,000 |

### Balanced Dataset

A balanced subset of 12,000 labelled images was selected for model development.

| Class | Images |
|---|---:|
| Pneumonia | 6,000 |
| Non-Pneumonia | 6,000 |
| Total | 12,000 |

### Dataset Distribution

| Dataset | Pneumonia | Non-Pneumonia | Total | Percentage |
|---|---:|---:|---:|---:|
| Training | 4,200 | 4,200 | 8,400 | 70% |
| Validation | 900 | 900 | 1,800 | 15% |
| Testing | 900 | 900 | 1,800 | 15% |
| Total | 6,000 | 6,000 | 12,000 | 100% |

Patient-wise separation was maintained to prevent patient overlap between training, validation and testing datasets.

The evaluation test set was created from the labelled dataset and is different from the original unlabelled Kaggle competition test set.

## 7. Data Preprocessing

The following preprocessing operations were implemented:

- DICOM image reading using Pydicom.
- Modality lookup table application.
- Pixel intensity normalization.
- MONOCHROME1 image inversion where required.
- Conversion of DICOM images into PNG format.
- Image resizing to 224 × 224 pixels.
- Conversion into three-channel RGB images.
- Model-specific normalization.
- Training data augmentation using random rotation.
- Conversion into PyTorch tensors.
- Creation of training, validation and testing data loaders.

## 8. Vision Transformer Models

### Vision Transformer (ViT)

Architecture: `vit_tiny_patch16_224`

ViT divides images into patches and uses self-attention mechanisms to learn relationships between different image regions.

### Data-efficient Image Transformer (DeiT)

Architecture: `deit_tiny_patch16_224`

DeiT is a Vision Transformer architecture designed to improve training efficiency and performance when working with limited training data.

### Swin Transformer

Architecture: `swin_tiny_patch4_window7_224`

Swin Transformer uses hierarchical feature extraction and shifted-window attention mechanisms to capture local and global image features.

### MobileViT

Architecture: `mobilevit_s`

MobileViT combines convolutional operations with transformer-based representations to support computationally efficient image classification.

## 9. Model Training Configuration

| Parameter | Configuration |
|---|---|
| Input Image Size | 224 × 224 |
| Number of Classes | 2 |
| Training Epochs | 5 per model |
| Learning Rate | 0.0001 |
| Optimizer | AdamW |
| Loss Function | Cross-Entropy Loss |
| Random Seed | 42 |
| Training Environment | Kaggle |
| GPU Accelerator | NVIDIA Tesla T4 ×2 |
| Initial Model Weights | Pretrained |
| Checkpoint Selection | Best Validation Accuracy |

A batch size of 32 was used for ViT, DeiT and Swin Transformer. MobileViT was trained using a reduced batch size of 16 to address memory constraints.

The difference in batch size is a consideration when comparing model performance.

## 10. Model Evaluation

The trained models were evaluated using 1,800 held-out chest X-ray images.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Training and Validation Accuracy
- Training and Validation Loss

### Best Validation Accuracy

| Model | Validation Accuracy |
|---|---:|
| ViT | 78.17% |
| DeiT | 79.00% |
| Swin Transformer | 79.11% |
| MobileViT | 79.50% |

### Best Test Performance by Metric

| Evaluation Metric | Best Model | Score |
|---|---|---:|
| Accuracy | MobileViT | 80.72% |
| Precision | DeiT | 82.06% |
| Recall | ViT | 87.78% |
| F1-Score | MobileViT | 81.73% |
| ROC-AUC | MobileViT | 89.15% |

MobileViT achieved the highest accuracy, F1-score and ROC-AUC among the four evaluated models.

Complete comparative results are available in:

`results/model_comparison.csv`

### Performance Visualizations

#### Accuracy Comparison

![Accuracy Comparison](results/accuracy_comparison.png)

#### Overall Performance Comparison

![Performance Comparison](results/performance_comparison.png)

#### Confusion Matrices

![Confusion Matrices](results/confusion_matrices.png)

#### ROC Curves

![ROC Curves](results/roc_curves.png)

#### Training and Validation Accuracy

![Accuracy Curves](results/accuracy_curves.png)

#### Training and Validation Loss

![Loss Curves](results/loss_curves.png)

## 11. Healthcare Knowledge Base

The healthcare chatbot uses information collected from six trusted healthcare resources.

| Document | Organization |
|---|---|
| Pneumonia | MedlinePlus |
| Pneumonia in Children | WHO |
| Pneumonia Symptoms | NHLBI |
| Pneumonia Causes | NHLBI |
| Pneumonia Treatment | NHLBI |
| Chest X-Ray | MedlinePlus |

The documents are collected, cleaned, divided into smaller text chunks, converted into embeddings and stored in a FAISS vector database.

## 12. RAG and Large Language Model

The project implements Retrieval-Augmented Generation to generate healthcare-related educational answers.

### RAG Configuration

| Component | Configuration |
|---|---|
| Embedding Model | sentence-transformers/all-MiniLM-L6-v2 |
| Embedding Dimensions | 384 |
| Vector Database | FAISS |
| Language Model | google/flan-t5-base |
| Text Chunk Size | 800 characters |
| Chunk Overlap | 150 characters |
| Retrieval Count | Up to 3 documents |
| Maximum Input Length | 512 tokens |
| Maximum Generated Tokens | 200 |
| Execution Device | CPU |

The chatbot retrieves relevant information based on the user's question and provides the retrieved context to the language model.

The application displays the generated answer along with retrieved source links. These links identify retrieved documents but do not guarantee support for every generated statement.

## 13. Streamlit Application

The application consists of four main pages.

### Home

- Project introduction.
- Dataset information.
- Model performance summary.
- System features.

### Chest X-ray Analysis

- Chest X-ray image upload.
- Selection of four trained classification models.
- Image preview.
- Pneumonia and Non-Pneumonia classification.
- Model score visualization.
- Educational research disclaimers.

### Model Performance Dashboard

- Comparative evaluation metrics.
- Model comparison table.
- Confusion matrices.
- ROC curves.
- Training and validation graphs.
- Dataset distribution.
- CSV and graph download functionality.

### AI Healthcare Chatbot

- Interactive healthcare question answering.
- RAG-based information retrieval.
- FLAN-T5 answer generation.
- Retrieved source links.
- Conversation history display.
- Clear chat functionality.
- Healthcare safety disclaimers.

## 14. Application Testing

### Chest X-ray Classification Testing

| Model | Actual Label | Predicted Label | Model Score | Result |
|---|---|---|---:|---|
| MobileViT | Pneumonia | Pneumonia | 70.57% | Correct |
| MobileViT | Non-Pneumonia | Non-Pneumonia | 96.52% | Correct |
| ViT | Pneumonia | Pneumonia | 52.94% | Correct |
| DeiT | Pneumonia | Non-Pneumonia | 55.48% | Incorrect |
| Swin Transformer | Pneumonia | Pneumonia | 88.54% | Correct |
| MobileViT (DICOM) | Pneumonia | Pneumonia | 58.71% | Correct |

All four models successfully generated predictions through the application.

The DeiT misclassification demonstrates that individual model predictions can be incorrect.

These sample tests verify application functionality and do not constitute an independent accuracy assessment. The DICOM sample was selected from the original labelled dataset and may overlap with training data.

### Image Format Testing

| Format | Status |
|---|---|
| PNG | Successfully tested |
| DICOM | Successfully tested |
| JPG | Implemented in prediction pipeline; UI verification pending |
| JPEG | Implemented in prediction pipeline; UI verification pending |

### Chatbot Testing

| Question | Evaluation |
|---|---|
| What is pneumonia? | Satisfactory |
| What are the symptoms of pneumonia? | Satisfactory |
| What causes pneumonia? | Partially complete |
| How is pneumonia treated? | Partially complete |
| What is a chest X-ray? | Partially relevant |
| Who invented the telephone? | Correctly declined |

The chatbot successfully demonstrated information retrieval, answer generation and source display.

The six-question evaluation is qualitative and does not represent a formal chatbot accuracy benchmark.

## 15. Project Folder Structure

```text
Smart-Healthcare-Information-Assistant/
|
|-- assets/
|   |-- sample_images/
|
|-- dataset/
|   |-- dataset_instructions.md
|
|-- models/
|   |-- model_loader.py
|   |-- train_vit.py
|   |-- train_deit.py
|   |-- train_swin.py
|   |-- train_mobilevit.py
|
|-- rag/
|   |-- knowledge_base/
|   |-- vector_store/
|   |-- sources.json
|   |-- document_loader.py
|   |-- embeddings.py
|   |-- vector_database.py
|   |-- test_retrieval.py
|   |-- llm.py
|   |-- chatbot.py
|
|-- results/
|   |-- model_comparison.csv
|   |-- accuracy_comparison.png
|   |-- performance_comparison.png
|   |-- confusion_matrices.png
|   |-- roc_curves.png
|   |-- accuracy_curves.png
|   |-- loss_curves.png
|
|-- utils/
|   |-- preprocessing.py
|   |-- data_loader.py
|   |-- training.py
|   |-- evaluation.py
|   |-- prediction.py
|   |-- test_prediction.py
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .env.example
```

Private dataset images, trained model weights, locally generated knowledge base files and vector database files are excluded from the GitHub repository.

## 16. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/laya107/Smart-Healthcare-Information-Assistant.git
cd Smart-Healthcare-Information-Assistant
```

### Step 2: Create a Virtual Environment

Python 3.11 is recommended.

```bash
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Trained Model Weights

Place the corresponding trained model checkpoint files inside the `results` folder:

```text
ViT_best.pth
DeiT_best.pth
Swin_best.pth
MobileViT_best.pth
```

These files are not included in the GitHub repository. They must be obtained from the project's saved training outputs or recreated using the training pipeline.

### Step 5: Build the Healthcare Knowledge Base

```bash
python -m rag.document_loader
```

### Step 6: Create the FAISS Vector Database

```bash
python -m rag.vector_database
```

### Step 7: Test the Healthcare Chatbot

```bash
python -m rag.chatbot
```

### Step 8: Run the Streamlit Application

```bash
streamlit run app.py
```

Open the application at:

http://localhost:8501

Internet access is required for initial pretrained model downloads and healthcare document collection.

Sufficient RAM, available disk space and virtual memory are required to load the language model. Windows paging file limitations may cause memory-related errors on low-memory systems.

## 17. Research Limitations

- The classification models were trained using a balanced subset of the original RSNA dataset.
- Model training was limited to five epochs.
- MobileViT used a different training batch size because of memory constraints.
- External clinical dataset validation has not been performed.
- Model scores are not calibrated clinical probabilities.
- Classification models may produce false-positive and false-negative predictions.
- The healthcare knowledge base is limited to six documents.
- Generated chatbot answers may be incomplete, inaccurate or insufficiently relevant.
- Retrieved source links do not guarantee factual grounding of every statement.
- The chatbot does not perform live internet searches.
- Conversation history is displayed, but questions are processed independently.
- JPG and JPEG upload functionality has not been fully verified through the interface.
- The system has not been clinically validated.

## 18. Future Enhancements

- Expand the healthcare knowledge base.
- Improve document retrieval and answer relevance.
- Evaluate alternative Large Language Models.
- Implement explainable AI visualization techniques.
- Improve model performance through hyperparameter optimization.
- Evaluate models using external healthcare datasets.
- Implement model confidence calibration.
- Conduct systematic chatbot evaluation using a larger benchmark.
- Improve medical safety safeguards.
- Optimize application memory consumption.
- Investigate secure cloud deployment.

## 19. Conclusion

The Smart Healthcare Information Assistant demonstrates the integration of Vision Transformer-based chest X-ray classification and Retrieval-Augmented Generation within a unified research application.

Four Vision Transformer architectures were implemented and comparatively evaluated. MobileViT achieved the highest test accuracy of 80.72% and ROC-AUC of 89.15% on the selected balanced dataset.

The RAG-based healthcare chatbot demonstrates the ability to retrieve healthcare information and generate educational answers using FLAN-T5.

The project provides a foundation for further research in medical image classification, healthcare information retrieval and AI-powered healthcare applications.

## 20. References

- RSNA Pneumonia Detection Challenge: https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge
- MedlinePlus Pneumonia: https://medlineplus.gov/pneumonia.html
- WHO Pneumonia: https://www.who.int/news-room/fact-sheets/detail/pneumonia
- NHLBI Pneumonia Symptoms: https://www.nhlbi.nih.gov/health/pneumonia/symptoms
- NHLBI Pneumonia Causes: https://www.nhlbi.nih.gov/health/pneumonia/causes
- NHLBI Pneumonia Treatment: https://www.nhlbi.nih.gov/health/pneumonia/treatment
- MedlinePlus Chest X-Ray: https://medlineplus.gov/ency/article/003804.htm
- PyTorch: https://pytorch.org/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- FLAN-T5 Base: https://huggingface.co/google/flan-t5-base
- FAISS: https://github.com/facebookresearch/faiss
- Streamlit: https://streamlit.io/

## Author

**Vedashree S**

M.Tech in Data Science

JSS Academy of Technical Education, Bengaluru

## Disclaimer

This application is developed exclusively for academic, educational and research purposes. It is not intended to replace qualified medical professionals, clinical diagnosis or medical treatment.