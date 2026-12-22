#!/usr/bin/env bash
# End-to-end validation script for the Distributed Semantic Cache & Stateful Routing System.
#
# Usage:
#   docker compose up --build -d
#   bash scripts/e2e_test.sh
#
# Checks:
#   1. FastAPI gateway health check and 3-node Redis cluster registration
#   2. Consistent hash stability: identical system_prompt -> same Redis node
#   3. Semantic cache hit: repeated query hits cache with lower latency
#   4. Cluster stats endpoint reports cache hits and LLM calls saved

set -euo pipefail

GATEWAY="http://localhost:8080"
PASS=0
FAIL=0

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

pass() { echo -e "${GREEN}[PASS]${NC} $1"; PASS=$((PASS+1)); }
fail() { echo -e "${RED}[FAIL]${NC} $1"; FAIL=$((FAIL+1)); }

echo "=== Distributed Semantic Cache E2E Validation ==="
echo "Gateway: $GATEWAY"
echo ""

# ---------------------------------------------------------------
# Test 1: Health check & cluster topology
# ---------------------------------------------------------------
echo "[1] Gateway health check & 3-node Redis cluster"
HEALTH=$(curl -sf "$GATEWAY/health" || echo "")
if echo "$HEALTH" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['status']=='ok' and len(d['redis_nodes'])==3 and d['virtual_nodes_per_node']==150" 2>/dev/null; then
  pass "Gateway /health OK with 3 Redis nodes and 150 virtual nodes/node"
  echo "    Nodes: $(echo "$HEALTH" | python3 -c "import sys,json; print(json.load(sys.stdin).get('redis_nodes','?'))")"
else
  fail "Gateway /health failed or unexpected topology: $HEALTH"
fi

echo ""

# ---------------------------------------------------------------
# Test 2: Consistent hash stability
# ---------------------------------------------------------------
echo "[2] Consistent hash stability (5 identical system_prompt requests -> same Redis node)"
NODES=()
for i in {1..5}; do
  RESP=$(curl -sf -X POST "$GATEWAY/query" \
    -H "Content-Type: application/json" \
    -d '{"system_prompt":"You are a geography expert.","query":"Capital of France?"}' || echo "")
  NODE=$(echo "$RESP" | python3 -c "import sys,json; print(json.load(sys.stdin).get('redis_node','ERROR'))" 2>/dev/null || echo "ERROR")
  NODES+=("$NODE")
done

UNIQUE=$(printf '%s\n' "${NODES[@]}" | sort -u | wc -l | tr -d ' ')
if [ "$UNIQUE" -eq 1 ] && [ "${NODES[0]}" != "ERROR" ]; then
  pass "Consistent routing: all 5 requests -> ${NODES[0]}"
else
  fail "Routing unstable: got $UNIQUE distinct nodes (${NODES[*]})"
fi

echo ""

# ---------------------------------------------------------------
# Test 3: Semantic cache hit
# ---------------------------------------------------------------
echo "[3] Semantic cache hit (second identical query should hit cache)"
QUERY_PAYLOAD='{"system_prompt":"You are helpful.","query":"What is the speed of light?"}'

RESP1=$(curl -sf -X POST "$GATEWAY/query" \
  -H "Content-Type: application/json" \
  -d "$QUERY_PAYLOAD" || echo "")
HIT1=$(echo "$RESP1" | python3 -c "import sys,json; print(json.load(sys.stdin).get('cache_hit','?'))" 2>/dev/null || echo "?")
LAT1=$(echo "$RESP1" | python3 -c "import sys,json; print(round(json.load(sys.stdin).get('latency_ms',0),1))" 2>/dev/null || echo "?")

RESP2=$(curl -sf -X POST "$GATEWAY/query" \
  -H "Content-Type: application/json" \
  -d "$QUERY_PAYLOAD" || echo "")
HIT2=$(echo "$RESP2" | python3 -c "import sys,json; print(json.load(sys.stdin).get('cache_hit','?'))" 2>/dev/null || echo "?")
LAT2=$(echo "$RESP2" | python3 -c "import sys,json; print(round(json.load(sys.stdin).get('latency_ms',0),1))" 2>/dev/null || echo "?")

echo "    1st call -> cache_hit: $HIT1, latency: ${LAT1}ms"
echo "    2nd call -> cache_hit: $HIT2, latency: ${LAT2}ms"

if [ "$HIT2" = "True" ]; then
  pass "2nd call cache_hit=True (semantic cache working)"
else
  fail "2nd call cache_hit=$HIT2 (expected True)"
fi

echo ""

# ---------------------------------------------------------------
# Test 4: Cluster stats endpoint
# ---------------------------------------------------------------
echo "[4] Cluster stats endpoint"
STATS=$(curl -sf "$GATEWAY/stats" || echo "")
if echo "$STATS" | python3 -c "import sys,json; d=json.load(sys.stdin); assert d['total_requests']>0 and d['cache_hits']>0" 2>/dev/null; then
  pass "Gateway /stats reports live cache metrics"
  echo "    Stats: $STATS"
else
  fail "Gateway /stats failed or returned unexpected data: $STATS"
fi

echo ""
echo "=== Summary ==="
echo -e "  ${GREEN}PASS: $PASS${NC}  ${RED}FAIL: $FAIL${NC}"
if [ "$FAIL" -eq 0 ]; then
  echo -e "  ${GREEN}All checks passed${NC}"
  exit 0
else
  echo -e "  ${RED}$FAIL check(s) failed${NC}"
  exit 1
fi
