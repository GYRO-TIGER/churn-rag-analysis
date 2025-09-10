param(
    [string]$dataset = ""
)

Write-Host "======================================================"
Write-Host "   Churn Prediction + RAG Assistant Pipeline Runner"
Write-Host "======================================================"
Write-Host ""

# If dataset not passed as argument, ask user interactively
if (-not $dataset) {
    Write-Host "Please select a dataset:"
    Write-Host " 1) sample (telecom style)"
    Write-Host " 2) banking"
    Write-Host " 3) cloud"
    Write-Host " 4) ecommerce"
    Write-Host " 5) fitness"
    Write-Host " 6) insurance"
    Write-Host " 7) learning"
    Write-Host " 8) ridesharing"
    Write-Host " 9) saas"
    Write-Host " 10) streaming"
    Write-Host " 11) telecom"
    Write-Host " 12) custom (your own data in data/custom/)"
    $choice = Read-Host "Enter choice (1-12)"

    switch ($choice) {
        1 { $dataset = "sample" }
        2 { $dataset = "banking" }
        3 { $dataset = "cloud" }
        4 { $dataset = "ecommerce" }
        5 { $dataset = "fitness" }
        6 { $dataset = "insurance" }
        7 { $dataset = "learning" }
        8 { $dataset = "ridesharing" }
        9 { $dataset = "saas" }
        10 { $dataset = "streaming" }
        11 { $dataset = "telecom" }
        12 { $dataset = "custom" }
        default { Write-Host "Invalid choice. Defaulting to sample."; $dataset = "sample" }
    }
}

Write-Host ""
Write-Host "Using dataset: $dataset"
Write-Host ""

# If dataset folder doesn’t exist, auto-generate unless it's 'custom'
if (-not (Test-Path "data\$dataset")) {
    if ($dataset -eq "custom") {
        Write-Host "⚠️ Custom dataset selected but no files found in data\custom\."
        Write-Host "Please place customers.csv, usage.csv, billing.csv, tickets_feedback.csv before continuing."
        exit 1
    } else {
        Write-Host "Dataset '$dataset' not found in data/. Generating it automatically..."
        python src/sample_data_generator.py --dataset $dataset
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

# Step 1: Data prep
Write-Host "`n================ Step 1: Preparing data ================"
python -m src.data_prep --dataset $dataset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Step 2: Train
Write-Host "`n================ Step 2: Training churn model ================"
python -m src.train --dataset $dataset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Step 3: Score
Write-Host "`n================ Step 3: Scoring customers ================"
python -m src.score --dataset $dataset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Step 4: RAG ingest
Write-Host "`n================ Step 4: Building RAG knowledge base ================"
python -m src.rag.ingest --dataset $dataset
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Step 5: Launch Streamlit
Write-Host "`n================ Step 5: Launching dashboard + chatbot ================"
streamlit run app/streamlit_app.py -- --dataset $dataset
