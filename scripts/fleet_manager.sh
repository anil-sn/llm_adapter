#!/usr/bin/env bash
# Unified Fleet Manager for Embedding + Reranking Services
# Manages both services as a single fleet for easier operations
#
# Author: Anil Srirangapatna Nagesh
# Version: 1.0

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

EMBED_CONFIG="config/config-nemotron-embed-8b.yaml"
RERANK_CONFIG="config/config-bge-reranker-v2-m3.yaml"

print_usage() {
    cat << EOF
Unified Fleet Manager - Embedding + Reranking Services

Usage: $0 <command>

Commands:
  start       Start both embedding and reranker services
  stop        Stop both services gracefully
  restart     Restart the entire fleet
  status      Show fleet status and health
  health      Quick health check of all endpoints
  logs        Tail all service logs

Fleet Configuration:
  Embeddings: 4 replicas (GPUs 0,1,2,3) - Ports 8000-8003
  Reranker:   1 replica  (GPU 1)        - Port 8100
  Gateway:    Unified    (Port 8888)    - Auto-discovers all models

Examples:
  $0 start    # Start the entire fleet
  $0 status   # Check what's running
  $0 logs     # Watch all service logs
EOF
}

start_fleet() {
    echo "==================================================================="
    echo " Starting Embedding + Reranking Fleet"
    echo "==================================================================="
    echo ""

    echo "[1/2] Starting Embedding Service (4 GPUs)..."
    LLM_CONFIG="$EMBED_CONFIG" uv run python scripts/setup/llm_manager.py start
    echo ""

    echo "[2/2] Starting Reranker Service (GPU 1)..."
    LLM_CONFIG="$RERANK_CONFIG" uv run python scripts/setup/llm_manager.py start
    echo ""

    echo "==================================================================="
    echo " Fleet Startup Complete!"
    echo "==================================================================="
    echo ""
    echo "Unified Gateway: http://localhost:8888"
    echo ""
    echo "Available models:"
    echo "  - nemotron-3-embed-8b   (4 replicas, load balanced)"
    echo "  - bge-reranker-v2-m3    (1 replica)"
    echo ""
    echo "Check status: $0 status"
    echo "Check health: $0 health"
    echo "View logs:    $0 logs"
}

stop_fleet() {
    echo "==================================================================="
    echo " Stopping Embedding + Reranking Fleet"
    echo "==================================================================="
    echo ""

    echo "[1/2] Stopping Reranker Service..."
    LLM_CONFIG="$RERANK_CONFIG" uv run python scripts/setup/llm_manager.py stop || true
    echo ""

    echo "[2/2] Stopping Embedding Service..."
    LLM_CONFIG="$EMBED_CONFIG" uv run python scripts/setup/llm_manager.py stop || true
    echo ""

    echo "==================================================================="
    echo " Fleet Stopped"
    echo "==================================================================="
}

restart_fleet() {
    echo "Restarting Embedding + Reranking Fleet..."
    echo ""
    stop_fleet
    echo ""
    sleep 2
    echo ""
    start_fleet
}

show_status() {
    echo "==================================================================="
    echo " Fleet Status"
    echo "==================================================================="
    echo ""

    embed_count=$(pgrep -f 'embedder/server.py' | wc -l)
    rerank_count=$(pgrep -f 'reranker/server.py' | wc -l)
    gateway_count=$(pgrep -f 'llm_adapter.gateway.server' | wc -l)

    echo "Service                  Status      Replicas"
    echo "---------------------------------------------------"

    if [ "$embed_count" -gt 0 ]; then
        echo "Embedding (Nemotron)     ✓ RUNNING   $embed_count/4"
    else
        echo "Embedding (Nemotron)     ✗ STOPPED   0/4"
    fi

    if [ "$rerank_count" -gt 0 ]; then
        echo "Reranker (BGE-v2-M3)     ✓ RUNNING   $rerank_count/1"
    else
        echo "Reranker (BGE-v2-M3)     ✗ STOPPED   0/1"
    fi

    if [ "$gateway_count" -gt 0 ]; then
        echo "Gateway                  ✓ RUNNING   $gateway_count"
    else
        echo "Gateway                  ✗ STOPPED   0"
    fi

    echo ""

    # Show GPU usage if nvidia-smi available
    if command -v nvidia-smi &> /dev/null; then
        echo "GPU Memory Usage:"
        echo "---------------------------------------------------"
        nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | \
            awk -F', ' '{printf "GPU %s: %s / %s (%s)\n", $1, $3, $4, $2}'
        echo ""
    fi

    # Show unified model registry
    if [ "$gateway_count" -gt 0 ]; then
        echo "Models (http://localhost:8888/v1/models):"
        echo "---------------------------------------------------"
        curl -s http://localhost:8888/v1/models 2>/dev/null | \
            jq -r '.data[] | "  - " + .id' 2>/dev/null || echo "  (gateway not responding)"
        echo ""
    fi
}

check_health() {
    echo "==================================================================="
    echo " Fleet Health Check"
    echo "==================================================================="
    echo ""

    # Check gateway
    echo -n "Gateway (8888):          "
    if curl -s http://localhost:8888/health > /dev/null 2>&1; then
        echo "✓ HEALTHY"
    else
        echo "✗ UNHEALTHY"
    fi

    # Check embedding replicas
    for port in 8000 8001 8002 8003; do
        echo -n "Embedder replica (${port}): "
        if curl -s http://localhost:${port}/health 2>/dev/null | grep -q '"ready":true'; then
            echo "✓ HEALTHY"
        else
            echo "✗ UNHEALTHY"
        fi
    done

    # Check reranker
    echo -n "Reranker (8100):         "
    if curl -s http://localhost:8100/health 2>/dev/null | grep -q '"ready":true'; then
        echo "✓ HEALTHY"
    else
        echo "✗ UNHEALTHY"
    fi

    echo ""
}

tail_logs() {
    echo "==================================================================="
    echo " Fleet Logs (Ctrl+C to stop)"
    echo "==================================================================="
    echo ""

    log_dir="$PROJECT_ROOT/logs"

    # Use multitail if available, otherwise fallback to tail
    if command -v multitail &> /dev/null; then
        multitail \
            -l "tail -f $log_dir/embedder_replica_0.log" \
            -l "tail -f $log_dir/embedder_replica_1.log" \
            -l "tail -f $log_dir/embedder_replica_2.log" \
            -l "tail -f $log_dir/embedder_replica_3.log" \
            -l "tail -f $log_dir/reranker_replica_0.log" \
            -l "tail -f $log_dir/nemo_gateway.log"
    else
        # Fallback to basic tail
        tail -f \
            "$log_dir"/embedder_replica_*.log \
            "$log_dir"/reranker_replica_*.log \
            "$log_dir"/nemo_gateway.log
    fi
}

# Main command dispatcher
case "${1:-}" in
    start)
        start_fleet
        ;;
    stop)
        stop_fleet
        ;;
    restart)
        restart_fleet
        ;;
    status)
        show_status
        ;;
    health)
        check_health
        ;;
    logs)
        tail_logs
        ;;
    ""|-h|--help|help)
        print_usage
        ;;
    *)
        echo "Error: Unknown command '$1'"
        echo ""
        print_usage
        exit 1
        ;;
esac
