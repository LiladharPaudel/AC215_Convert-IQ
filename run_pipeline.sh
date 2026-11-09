#!/usr/bin/env bash
# ConverterIQ: run the whole Milestone 2 pipeline with one command.
#
#   ./run_pipeline.sh                 app + RAG index + ML preprocess + baselines + inference check
#   ./run_pipeline.sh --train         also train the final CNN (~1 h on CPU; the trained model is already committed)
#   ./run_pipeline.sh --skip-rag      no GCP credentials? skip the knowledge-base build
#   ./run_pipeline.sh --skip-ml       no raw dataset? skip the ML stages
#   ./run_pipeline.sh --down          stop the app when finished
#
# Stages (each is a docker-compose service; see docker-compose.yml):
#   1. api + web + chromadb           dc up -d --build
#   2. rag-index                      chunk -> embed (Vertex AI) -> ChromaDB, then the --example run
#   3. ml-preprocess                  id_mea_2.json -> episode-aware split -> tensors
#   4. ml-baselines                   decision tree + random forest -> modeling/baseline_results.json
#   4b. ml-evaluate                   test metrics for the committed CNN -> data/processed/test_metrics.json
#   5. ml-train   (--train only)      final 1D CNN -> data/processed/final_cnn_k5_alpha040.keras
#   6. ml-infer                       one sample cycle through the saved CNN -> data/examples/
set -euo pipefail
cd "$(dirname "$0")"

TRAIN=0; RAG=1; ML=1; DOWN=0
for a in "$@"; do
  case "$a" in
    --train) TRAIN=1 ;;
    --skip-rag) RAG=0 ;;
    --skip-ml) ML=0 ;;
    --down) DOWN=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown flag: $a"; exit 1 ;;
  esac
done

dc()   { docker compose "$@" || { warn "docker compose failed once (often a transient credential-helper error); retrying"; sleep 3; docker compose "$@"; }; }
say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!! %s\033[0m\n' "$*"; }
t0=$(date +%s)

# ---------------------------------------------------------------- preflight
command -v docker >/dev/null || { echo "docker not found; start Docker Desktop (WSL integration on)"; exit 1; }
[ -f .env ] || { cp .env.example .env; warn "created .env from .env.example; set GCP_PROJECT for the assistant"; }

if [ "$RAG" = 1 ] && [ ! -f secrets/llm-service-account.json ]; then
  warn "secrets/llm-service-account.json not found; skipping the RAG index (use --skip-rag to silence this)"
  RAG=0
fi
if [ "$ML" = 1 ] && [ ! -f ml/data/id_mea_2.json ]; then
  warn "ml/data/id_mea_2.json not found; skipping ML stages (use --skip-ml to silence this)"
  ML=0
fi

# ---------------------------------------------------------------- 1. app
say "1/6  app: api + web + chromadb"
dc up -d --build
echo "    UI  http://localhost:5173     API  http://localhost:8000/docs"

# ---------------------------------------------------------------- 2. RAG
if [ "$RAG" = 1 ]; then
  say "2/6  rag-index: chunk -> embed -> load"
  dc run --build --rm rag-index --all
  say "2/6  rag-index: end-to-end example -> backend/rag_data/outputs/example-retrieval.md"
  dc run --rm rag-index --example
else
  say "2/6  rag-index: skipped"
fi

# ---------------------------------------------------------------- 3-6. ML
if [ "$ML" = 1 ]; then
  say "3/6  ml-preprocess: raw JSON -> split -> tensors"
  dc run --build --rm ml-preprocess

  say "4/6  ml-baselines: decision tree + random forest"
  dc run --rm ml-baselines

  say "4b/6 ml-evaluate: held-out test metrics for the committed CNN (raw + temperature-scaled)"
  dc run --rm ml-evaluate

  if [ "$TRAIN" = 1 ]; then
    say "5/6  ml-train: final 1D CNN (this is the slow one)"
    dc run --rm ml-train
  else
    say "5/6  ml-train: skipped (trained model is committed; pass --train to retrain)"
  fi

  say "6/6  ml-infer: one sample cycle through the saved CNN"
  mkdir -p ml/data/examples
  python3 - <<'EOF'
import json
ep = json.load(open("backend/sample_data/episode_phase_c_open.json"))
rec = ep[8] if isinstance(ep, list) else ep["records"][8]       # a faulty cycle
wave = rec["mea_value"] if isinstance(rec, dict) else rec
json.dump({"mea_value": wave}, open("ml/data/examples/one_cycle.json", "w"))
EOF
  dc run --rm ml-infer --input data/examples/one_cycle.json --output data/examples/one_cycle_out.json
  echo "    wrote ml/data/examples/one_cycle_out.json"
else
  say "3-6/6  ML stages: skipped"
fi

# ---------------------------------------------------------------- summary
say "done in $(( $(date +%s) - t0 ))s"
docker ps --format '    {{.Names}}  {{.Status}}  {{.Ports}}' | grep ac215 || true
echo
echo "    RAG logs      backend/rag_data/outputs/logs/"
echo "    RAG example   backend/rag_data/outputs/example-retrieval.md"
echo "    ML tensors    ml/data/processed/      ML results  ml/modeling/*_results.json, ml/data/processed/test_metrics.json"
echo "    Inference     ml/data/examples/one_cycle_out.json"

if [ "$DOWN" = 1 ]; then say "stopping app"; docker compose down; fi
