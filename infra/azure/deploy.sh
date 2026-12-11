#!/usr/bin/env bash
# Deploys DocuMind to Azure Container Apps.
#   - Azure Container Registry builds the image (no local Docker needed)
#   - Qdrant runs as an internal-only container app with an Azure Files volume
#   - The app container gets secrets as Container Apps secrets (Key Vault references also work)
#   - App SQLite + uploads are container-local (single replica demo). For production move them to
#     Azure Database for PostgreSQL (LangGraph PostgresSaver) and Blob Storage; see README.
# Usage: cp .env.example .env && fill it in, then:  ./infra/azure/deploy.sh
set -euo pipefail

RG=${RG:-documind-rg}
LOCATION=${LOCATION:-centralindia}
ACR=${ACR:-documindacr$RANDOM}
ENV_NAME=${ENV_NAME:-documind-env}
STORAGE=${STORAGE:-documindst$RANDOM}
APP=documind
QDRANT=documind-qdrant

set -a; source .env; set +a

az group create -n "$RG" -l "$LOCATION" -o none
az acr create -g "$RG" -n "$ACR" --sku Basic --admin-enabled true -o none
az acr build -r "$ACR" -t documind:latest .

az containerapp env create -g "$RG" -n "$ENV_NAME" -l "$LOCATION" -o none

# Persistent storage for Qdrant
az storage account create -g "$RG" -n "$STORAGE" -l "$LOCATION" --sku Standard_LRS -o none
KEY=$(az storage account keys list -g "$RG" -n "$STORAGE" --query "[0].value" -o tsv)
for share in qdrant; do
  az storage share-rm create -g "$RG" --storage-account "$STORAGE" -n "$share" --quota 10 -o none
  az containerapp env storage set -g "$RG" -n "$ENV_NAME" --storage-name "$share" \
    --azure-file-account-name "$STORAGE" --azure-file-account-key "$KEY" \
    --azure-file-share-name "$share" --access-mode ReadWrite -o none
done

# Qdrant: internal ingress only (never exposed to the internet), data on the Azure Files share
ENV_ID=$(az containerapp env show -g "$RG" -n "$ENV_NAME" --query id -o tsv)
cat > /tmp/qdrant-app.yaml <<YAML
location: $LOCATION
properties:
  environmentId: $ENV_ID
  configuration:
    ingress: { external: false, targetPort: 6333, transport: http }
  template:
    containers:
      - name: qdrant
        image: qdrant/qdrant:v1.20.0
        resources: { cpu: 0.5, memory: 1Gi }
        volumeMounts: [ { volumeName: qdrant-data, mountPath: /qdrant/storage } ]
    scale: { minReplicas: 1, maxReplicas: 1 }
    volumes: [ { name: qdrant-data, storageType: AzureFile, storageName: qdrant } ]
YAML
az containerapp create -g "$RG" -n "$QDRANT" --yaml /tmp/qdrant-app.yaml -o none

ACR_PW=$(az acr credential show -n "$ACR" --query "passwords[0].value" -o tsv)
az containerapp create -g "$RG" -n "$APP" --environment "$ENV_NAME" \
  --image "$ACR.azurecr.io/documind:latest" --registry-server "$ACR.azurecr.io" \
  --registry-username "$ACR" --registry-password "$ACR_PW" \
  --target-port 8000 --ingress external --min-replicas 1 --max-replicas 1 --cpu 1 --memory 2Gi \
  --secrets azure-openai-key="${AZURE_OPENAI_API_KEY:-none}" openai-key="${OPENAI_API_KEY:-none}" \
            tavily-key="${TAVILY_API_KEY:-none}" langsmith-key="${LANGSMITH_API_KEY:-none}" jwt-secret="$JWT_SECRET" \
  --env-vars LLM_PROVIDER="$LLM_PROVIDER" AZURE_OPENAI_ENDPOINT="${AZURE_OPENAI_ENDPOINT:-}" \
            AZURE_CHAT_DEPLOYMENT="${AZURE_CHAT_DEPLOYMENT:-}" AZURE_EMBEDDING_DEPLOYMENT="${AZURE_EMBEDDING_DEPLOYMENT:-}" \
            AZURE_OPENAI_API_KEY=secretref:azure-openai-key OPENAI_API_KEY=secretref:openai-key \
            TAVILY_API_KEY=secretref:tavily-key LANGSMITH_API_KEY=secretref:langsmith-key LANGSMITH_TRACING=true \
            LANGSMITH_PROJECT=documind JWT_SECRET=secretref:jwt-secret QDRANT_URL="http://$QDRANT" \
  -o none

FQDN=$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)
az containerapp update -g "$RG" -n "$APP" --set-env-vars CORS_ORIGINS="https://$FQDN" -o none
echo "DocuMind is live at https://$FQDN"
