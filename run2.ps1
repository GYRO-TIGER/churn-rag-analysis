param()

Write-Host "======================================================"
Write-Host "   Churn Prediction + RAG Assistant Pipeline Runner"
Write-Host "======================================================"
Write-Host ""

# List of datasets to process in sequence
$datasets = @(
    "sample",
    "banking",
    "cloud",
    "ecommerce",
    "fitness",
    "insurance",
    "learning",
    "ridesharing",
    "saas",
    "streaming",
    "telecom",
    "custom"
)

foreach ($dataset in $datasets) {
    Write-Host ""
    Write-Host "================ Processing dataset: $dataset ================"

    # Step 1: Data prep
    Write-Host "Step 1: Preparing data..."
    python -m src.data_prep --dataset $dataset
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # Step 2: Train
    Write-Host "Step 2: Training churn model..."
    python -m src.train --dataset $dataset
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # Step 3: Score
    Write-Host "Step 3: Scoring customers..."
    python -m src.score --dataset $dataset
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # Step 4: RAG ingest
    Write-Host "Step 4: Building RAG knowledge base..."
    python -m src.rag.ingest --dataset $dataset
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "✅ Finished dataset: $dataset"
}

Write-Host ""
Write-Host "======================================================"
Write-Host "   🎉 All datasets processed successfully!"
Write-Host "======================================================"
# Step 5: Launch Streamlit
Write-Host "`n================ Step 5: Launching dashboard + chatbot ================"
streamlit run app/streamlit_app.py -- --dataset $dataset
