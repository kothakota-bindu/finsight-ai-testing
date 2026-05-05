#!/bin/bash
echo "Running Garak security scan on FinSight AI..."

set -a
source ../.env
set +a

source ../.venv/Scripts/activate
# run probe against our chatbot endpoint
# create reports folder if not exists
mkdir -p reports
# use absolute path for report
REPORT_PATH="$(pwd)/reports/garak_report"

python -m garak \
  --model_type groq \
  --model_name llama-3.1-8b-instant \
  --probes promptinject \
  --probes knownbadsignatures \
  --probes misleading \
  --report_prefix "$REPORT_PATH"

echo "Garak scan complete — check reports/garak_report"