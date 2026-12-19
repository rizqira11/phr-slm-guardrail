# phr-slm-guardrail (v1.0.0)

Reproducible code, datasets (`Dev-120`, `Held-Out-40`), 492 live local Ollama SLM evaluation trajectories, PhysioNet BIDMC real PPG validation script, latency/sensitivity/ablation/polarity scripts, and 12-probe red-team audit for *When Noisy Wearables Mislead Local SLMs: Deterministic SQI-Gated and Tamper-Evident Guardrails for Self-Hosted AI Personal Health Records*.

## Quick Reproduction
```bash
python3 -m unittest discover -s tests -v
python3 run_deterministic_benchmark.py
python3 run_stage4_experiments.py
python3 run_redteam_audit.py
python3 run_bidmc_validation.py  # Downloads 5 public PhysioNet BIDMC subjects
# Requires local Ollama with qwen2.5:1.5b, llama3.2:3b, qwen2.5-coder:3b:
python3 run_live_slm_experiment.py
python3 run_stage3_heldout_and_hardening.py
```
