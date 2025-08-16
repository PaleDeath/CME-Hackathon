@echo off
setlocal enabledelayedexpansion

echo ========================================
echo  GCP Database Capacity Planner Deployment
echo ========================================

REM Check if gcloud is installed
gcloud version >nul 2>&1
if errorlevel 1 (
    echo ERROR: gcloud CLI not found. Please install Google Cloud SDK first.
    echo https://cloud.google.com/sdk/docs/install
    pause
    exit /b 1
)

REM Get project configuration
echo.
echo Setting up GCP configuration...
set /p PROJECT_ID="Enter your GCP Project ID: "
if "%PROJECT_ID%"=="" (
    echo ERROR: Project ID cannot be empty
    pause
    exit /b 1
)

set REGION=us-central1
set BUCKET=%PROJECT_ID%-dbcap-raw
set DATASET=dbcap
set SA_EMAIL=pipeline-runner@%PROJECT_ID%.iam.gserviceaccount.com

echo Using Project: %PROJECT_ID%
echo Using Region: %REGION%
echo.

REM Database configuration
echo Setting up database connection...
set /p PGHOST="Enter PostgreSQL host: "
set /p PGUSER="Enter PostgreSQL username: "
set /p PGPASSWORD="Enter PostgreSQL password: "
set /p PGDATABASE="Enter PostgreSQL database name: "
set TABLES_JSON=[]

echo.
echo ========================================
echo  Step 1: Authentication and Project Setup
echo ========================================

gcloud auth login
gcloud config set project %PROJECT_ID%

echo.
echo ========================================
echo  Step 2: Enable Required APIs
echo ========================================

echo Enabling APIs...
gcloud services enable bigquery.googleapis.com
gcloud services enable storage.googleapis.com
gcloud services enable cloudfunctions.googleapis.com
gcloud services enable run.googleapis.com
gcloud services enable scheduler.googleapis.com
gcloud services enable artifactregistry.googleapis.com
gcloud services enable aiplatform.googleapis.com

echo.
echo ========================================
echo  Step 3: Create Service Account
echo ========================================

echo Creating service account...
gcloud iam service-accounts create pipeline-runner --display-name="Pipeline Runner" --description="Service account for DB capacity pipeline"

echo Granting permissions...
gcloud projects add-iam-policy-binding %PROJECT_ID% --member="serviceAccount:%SA_EMAIL%" --role="roles/bigquery.dataEditor"
gcloud projects add-iam-policy-binding %PROJECT_ID% --member="serviceAccount:%SA_EMAIL%" --role="roles/storage.objectAdmin"
gcloud projects add-iam-policy-binding %PROJECT_ID% --member="serviceAccount:%SA_EMAIL%" --role="roles/run.invoker"
gcloud projects add-iam-policy-binding %PROJECT_ID% --member="serviceAccount:%SA_EMAIL%" --role="roles/aiplatform.user"

echo.
echo ========================================
echo  Step 4: Create Storage and BigQuery
echo ========================================

echo Creating storage bucket...
gsutil mb -l %REGION% gs://%BUCKET%

echo Creating BigQuery dataset...
bq --location=%REGION% mk -d %PROJECT_ID%:%DATASET%

echo.
echo ========================================
echo  Step 5: Prepare Cloud Function
echo ========================================

echo Creating Cloud Function requirements...
if not exist gcp\cf_ingest_data mkdir gcp\cf_ingest_data
echo pandas==2.2.2> gcp\cf_ingest_data\requirements.txt
echo google-cloud-storage==2.18.2>> gcp\cf_ingest_data\requirements.txt
echo psycopg2-binary==2.9.9>> gcp\cf_ingest_data\requirements.txt

echo.
echo ========================================
echo  Step 6: Deploy Cloud Function
echo ========================================

echo Deploying ingestion function...
gcloud functions deploy ingest_db_metrics ^
  --gen2 --region=%REGION% --runtime=python311 ^
  --source=gcp\cf_ingest_data --entry-point=ingest_db_metrics ^
  --trigger-http --no-allow-unauthenticated ^
  --service-account=%SA_EMAIL% ^
  --set-env-vars=PGHOST=%PGHOST%,PGUSER=%PGUSER%,PGPASSWORD=%PGPASSWORD%,PGDATABASE=%PGDATABASE%,GCS_BUCKET=%BUCKET%,GCS_PREFIX=raw/dbmetrics,TABLES_JSON=%TABLES_JSON%

if errorlevel 1 (
    echo ERROR: Failed to deploy Cloud Function
    pause
    exit /b 1
)

echo.
echo ========================================
echo  Step 7: Create Cloud Scheduler Job
echo ========================================

set CF_URL=https://%REGION%-%PROJECT_ID%.cloudfunctions.net/ingest_db_metrics

echo Creating daily scheduler job...
gcloud scheduler jobs create http ingest-db-metrics-daily ^
  --location=%REGION% --schedule="0 2 * * *" ^
  --uri=%CF_URL% --http-method=POST ^
  --oidc-service-account-email=%SA_EMAIL%

echo.
echo ========================================
echo  Step 8: Test Cloud Function
echo ========================================

echo Testing ingestion function...
gcloud functions call ingest_db_metrics --region=%REGION%

echo Checking if data was uploaded...
gsutil ls gs://%BUCKET%/raw/dbmetrics/ | head -5

echo.
echo ========================================
echo  Step 9: Setup BigQuery Tables
echo ========================================

echo Creating external table...
bq mk --external_table_definition=autodetect=true,format=CSV,uris=gs://%BUCKET%/raw/dbmetrics/*.csv ^
  %PROJECT_ID%:%DATASET%.raw_ext

echo Creating managed table...
bq query --use_legacy_sql=false ^
"CREATE OR REPLACE TABLE `%PROJECT_ID%.%DATASET%.raw` AS
 SELECT
   CAST(date AS DATE) AS date,
   CAST(table_name AS STRING) AS table_name,
   CAST(disk_used_gb AS FLOAT64) AS disk_used_gb,
   CAST(rows_inserted AS INT64) AS rows_inserted,
   CAST(rows_updated AS INT64) AS rows_updated,
   CAST(rows_deleted AS INT64) AS rows_deleted
 FROM `%PROJECT_ID%.%DATASET%.raw_ext`"

echo.
echo ========================================
echo  Step 10: Install Prophet and Run Forecast
echo ========================================

echo Installing Prophet locally...
.venv\Scripts\pip install prophet==1.1.6 google-cloud-bigquery==3.25.0

echo Authenticating for local BigQuery access...
gcloud auth application-default login

echo Running forecast...
set SOURCE_TABLE=%PROJECT_ID%.%DATASET%.raw
set FORECAST_TABLE=%PROJECT_ID%.%DATASET%.forecast

.venv\Scripts\python -c "from gcp.forecast.forecast_engine import generate_forecast; print(generate_forecast('%PROJECT_ID%','%SOURCE_TABLE%','%FORECAST_TABLE%'))"

if errorlevel 1 (
    echo WARNING: Forecast failed - continuing with UI deployment
)

echo.
echo ========================================
echo  Step 11: Build and Deploy Streamlit UI
echo ========================================

echo Creating Artifact Registry repository...
gcloud artifacts repositories create app-containers --repository-format=docker --location=%REGION%

echo Building Docker image...
copy /Y gcp\requirements.txt requirements.txt
set IMAGE=%REGION%-docker.pkg.dev/%PROJECT_ID%/app-containers/capacity-ui:latest

docker build -f gcp\Dockerfile -t %IMAGE% .
if errorlevel 1 (
    echo ERROR: Docker build failed
    pause
    exit /b 1
)

echo Pushing image...
docker push %IMAGE%

echo Deploying to Cloud Run...
gcloud run deploy capacity-ui ^
  --image %IMAGE% --region %REGION% --allow-unauthenticated ^
  --service-account=%SA_EMAIL% ^
  --set-env-vars=GCP_PROJECT=%PROJECT_ID%,FORECAST_TABLE=%FORECAST_TABLE%

if errorlevel 1 (
    echo ERROR: Cloud Run deployment failed
    pause
    exit /b 1
)

echo.
echo ========================================
echo  DEPLOYMENT COMPLETE!
echo ========================================

echo.
echo Your GCP Database Capacity Planner is now deployed:
echo.
echo 1. Cloud Function: ingest_db_metrics (runs daily at 2 AM UTC)
echo 2. BigQuery Dataset: %PROJECT_ID%.%DATASET%
echo 3. Storage Bucket: gs://%BUCKET%
echo 4. Streamlit UI: Check Cloud Run console for URL
echo.
echo To get your app URL:
echo   gcloud run services describe capacity-ui --region=%REGION% --format="value(status.url)"
echo.
echo To manually trigger data ingestion:
echo   gcloud functions call ingest_db_metrics --region=%REGION%
echo.
echo To view logs:
echo   gcloud functions logs read ingest_db_metrics --region=%REGION%
echo   gcloud run logs read capacity-ui --region=%REGION%

pause
