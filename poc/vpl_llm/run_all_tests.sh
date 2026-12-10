#!/usr/bin/env bash
# Unified verification runner for the entire VPL-LLM Proof of Concept (Phases 1-8)
# Location: poc/vpl_llm/run_all_tests.sh

set -euo pipefail

echo "========================================================================"
echo "1. Phase 1: Baseline 2x2 Matrix-Vector (Python Reference + VEM)"
echo "========================================================================"
python -m poc.vpl_llm.reference.reference
python -m pytest -v poc/vpl_llm/tests/software/test_matrix_vector.py

echo ""
echo "========================================================================"
echo "2. Phase 1 & 5 Scaled: Micro-LLM Sparse Linear & Nonlinear Ops (512/4096)"
echo "========================================================================"
python -m pytest -v poc/vpl_llm/tests/software/test_micro_llm_matrix_vector.py
python -m pytest -v poc/vpl_llm/tests/software/test_vpl_nonlinear_ops.py

echo ""
echo "========================================================================"
echo "3. Phase 2: Digital Hardware Backend (VPL -> Hardware IR -> Verilog)"
echo "========================================================================"
python -m pytest -v -s poc/vpl_llm/tests/digital/test_digital_matrix_vector.py

echo ""
echo "========================================================================"
echo "4. Phase 3: Analog Hardware Backend (VPL -> Analog IR -> ngspice)"
echo "========================================================================"
python -m pytest -v -s poc/vpl_llm/tests/analog/test_analog_matrix_vector.py

echo ""
echo "========================================================================"
echo "5. Phase 6: Full Micro-LLM Forward Pass & Autoregressive Generation"
echo "========================================================================"
python -m pytest -v poc/vpl_llm/tests/software/test_vpl_transformer.py

echo ""
echo "========================================================================"
echo "6. Phase 8: Closed-Loop Self-Hosting VPL Simulation Demo"
echo "========================================================================"
python -m poc.vpl_llm.demo

echo ""
echo "========================================================================"
echo "ALL VPL-LLM PROOF OF CONCEPT TESTS & DEMOS PASSED!"
echo "========================================================================"
