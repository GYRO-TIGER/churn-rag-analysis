**📊 Churn Prediction + RAG Assistant Pipeline**
📌 Overview

This project integrates churn prediction models with a Retrieval-Augmented Generation (RAG) assistant and an interactive Streamlit dashboard.
It supports multiple datasets (telecom, banking, streaming, insurance, etc.), enabling end-to-end automation — from data preparation → training → scoring → knowledge ingestion → dashboard + chatbot launch.

Additionally, it provides a voice command interface for running the pipeline, making it accessible even to non-technical users.

🚀 Features
 - 🔄 Multi-dataset support → Choose from telecom, banking, streaming, insurance, ridesharing, etc.
 - 🧹 Data preparation → Feature extraction + churn labeling.
 - 🤖 Churn prediction → Train models per dataset, save and reload automatically.
 - 📈 Scoring → Predict churn probability, risk bands, and save results.
 - 🗂 RAG assistant → Ingest dataset-specific documents into Chroma DB and power contextual Q&A.
 - 💬 Chatbot with fallback → If ingestion is missing, LLM still responds.
 - 🎙 Voice command integration → Launch the pipeline hands-free.
 - 📊 Streamlit dashboard → Interactive churn analytics + AI assistant.

🛠 Tools & Platforms
 - Python 3.12.8
 - Streamlit for dashboard
 - scikit-learn, pandas, joblib for ML
 - LangChain + Chroma for RAG
 - OpenAI API / LLMs for chatbot
 - PowerShell (run.ps1) for automation
 - SpeechRecognition / Pyttsx3 for voice commands


**⚙️ Installation**

Clone the repo:
```bash
    git clone https://github.com/yourusername/churn-rag-assistant.git
    cd churn-rag-assistant
```

Create a virtual environment:
```bash
    python -m venv venv
    venv\Scripts\activate   # Windows
    source venv/bin/activate # Linux/Mac
```

Install dependencies:
```bash
    pip install -r requirements.txt
```

Set your OpenAI API key (required for chatbot):
```bash
    setx OPENAI_API_KEY "your_api_key_here"
```

**▶️ Usage**
1. Run the Pipeline (Interactive Menu)

From the project root:
```bash
    .\run2.ps1
```

👉 You’ll be prompted to select a dataset (sample, banking, ridesharing, etc.).
👉 The pipeline automatically runs data prep → training → scoring → RAG ingest → Streamlit.

2. Run on a Specific Dataset Directly
```bash
    .\run.ps1 -dataset banking
```

3. Use Voice Commands (Optional)

You can trigger the pipeline using voice, e.g.:
    “Full analysis”

This executes run2.ps1 with the correct dataset automatically.

**📂 Project Structure**
```
projectSem7/
│── app/
│   └── streamlit_app.py        # Dashboard + chatbot
│
│── src/
│   ├── data_prep.py            # Prepares dataset + features
│   ├── train.py                # Trains churn models
│   ├── score.py                # Scores customers
│   ├── sample_data_generator.py # Auto-generates sample data/docs
│   ├── rag/
│   │   ├── ingest.py           # Builds Chroma DB index
│   │   ├── retriever.py        # Retrieves relevant docs
│   │   ├── query.py            # Handles queries (fallback if no RAG)
│   │   └── chains.py           # Dataset-aware pipelines
│   └── utils/                  # Shared helpers
│
│── models/                     # Saved models
│── outputs/                    # Predictions
│── docs/                       # Knowledge base per dataset
│── chroma/                     # Vector DB
│── requirements.txt
│── run.ps1                     # Automation script
```

📊 Supported Datasets
 - ✅ Sample (telecom style)
 - ✅ Banking
 - ✅ Cloud services
 - ✅ Ecommerce
 - ✅ Fitness
 - ✅ Insurance
 - ✅ Learning / EdTech
 - ✅ Ridesharing
 - ✅ SaaS
 - ✅ Streaming
 - ✅ Telecom
 - ✅ Custom (user-provided in data/custom/)

🔮 Future Scope
 - 📡 Real-time data integration (Kafka, APIs).
 - 🤖 Multi-model ensemble churn prediction.
 - 🌐 Cloud-native deployment (Docker + Kubernetes).
 - 🧠 Fine-tuned domain-specific LLMs for RAG.
 - 🎙 Enhanced voice assistant with natural conversation.

📚 References
 - Scikit-learn: https://scikit-learn.org
 - Pandas: https://pandas.pydata.org
 - LangChain: https://www.langchain.com
 - Chroma: https://www.trychroma.com
 - Streamlit: https://streamlit.io
 - OpenAI API: https://platform.openai.com