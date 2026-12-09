# Models measured for the roster

53 models measured, 12 pass the whole bar (smoke >= 15/16, valid >= 38/40, fitting >= 27/40, responsiveness >= 5.0/9, repeated lines <= 20%). Written by scripts/candidates_report.py.

| model | family | in roster | GPU GB (resident + active) | tok/s | smoke | valid | fitting /40 | responsive /9 | repeated lines | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| google/gemma-4-E4B-it | gemma4 | yes | 2.13 + 1.25 | 11.7 | 15/16 | 40/40 | 37 | 5.34 | 3/32 | PASSES |
| mistralai/Ministral-3-3B-Instruct-2512-BF16 | mistral3 | yes | 1.63 + 0.75 | 30.1 | 16/16 | 40/40 | 37 | 6.92 | 0/17 | PASSES |
| tencent/ContextPilot-E4B | gemma4 |  | 2.13 + 1.25 | 11.3 | 15/16 | 38/40 | 33 | 5.37 | 5/35 | PASSES |
| maritaca-ai/S5-nano | qwen35-block | yes | 1.94 + 1.18 | 12.3 | 16/16 | 39/40 | 33 | 9.0 | 0/10 | PASSES |
| nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 | gemma4 | yes | 2.13 + 1.25 | 11.0 | 16/16 | 40/40 | 32 | 6.31 | 1/25 | PASSES |
| ibm-granite/granite-4.1-3b | granite4d | yes | 1.68 + 0.48 | 19.3 | 16/16 | 40/40 | 32 | 9.0 | 0/12 | PASSES |
| tencent/WePocketModel1.0-4B | qwen35 | yes | 1.94 + 1.18 | 14.9 | 16/16 | 40/40 | 32 | 8.1 | 0/12 | PASSES |
| khazarai/Qwen3.5-4B-Agentic-Coding | qwen35 | yes | 1.94 + 1.18 | 14.8 | 16/16 | 40/40 | 29 | 8.6 | 0/10 | PASSES |
| Qwen/Qwen3.5-4B | qwen35 | yes | 1.94 + 1.18 | 13.9 | 16/16 | 40/40 | 29 | 8.31 | 0/13 | PASSES |
| allenai/DR-Tulu2-4B | qwen35 |  | 1.94 + 1.18 | 12.9 | 16/16 | 40/40 | 29 | 8.98 | 0/15 | PASSES |
| TokenRhythm/NeoHorse-1-4B | qwen35 | yes | 1.94 + 1.18 | 14.3 | 16/16 | 40/40 | 27 | 9.0 | 0/17 | PASSES |
| empero-ai/Qwen3.8-4B-Distill | qwen35 | yes | 1.94 + 1.18 | 14.8 | 16/16 | 40/40 | 27 | 8.47 | 0/17 | PASSES |
| XHToken/Spark-X2.6-4B | spark |  | 2.02 + 0.62 | 18.4 | 15/16 | 37/40 | 31 | 4.57 | 5/25 | fails |
| ibm-granite/granite-4.0-micro | granite |  | 1.68 + 0.48 | 22.2 | 16/16 | 40/40 | 29 | 1.5 | 25/30 | fails |
| unsloth/gemma-3-4b-it | gemma3 |  | 1.73 + 1.25 | 14.6 | 16/16 | 40/40 | 27 | 4.78 | 7/19 | fails |
| ai21labs/AI21-Jamba2-3B | jamba |  | 1.55 + 0.31 | 16.4 | 13/16 | 36/40 | 27 | 1.56 | 9/21 | fails |
| occ-ai/OCC-4B | qwen35 |  | 1.94 + 1.18 | 15.0 | 15/16 | 36/40 | 27 | - | - | fails |
| janhq/Jan-v3.5-4B | qwen3 |  | 1.98 + 0.72 | 17.1 | 16/16 | 40/40 | 26 | 7.65 | 0/15 | fails |
| Jackrong/DeepSeek-V4-Pro-Qwen3.5-4B | qwen35 |  | 1.94 + 1.18 | 15.6 | 16/16 | 40/40 | 25 | - | - | fails |
| ibm-granite/granite-4.0-h-micro | granite |  | 1.62 + 0.38 | 15.3 | 16/16 | 40/40 | 25 | - | - | fails |
| org2ai/Wald-4B | qwen35 |  | 1.94 + 1.18 | 15.0 | 16/16 | 40/40 | 24 | - | - | fails |
| hirundo-io/granite-4.1-3b-hardened | granite4d |  | 1.68 + 0.48 | 15.8 | 16/16 | 39/40 | 23 | - | - | fails |
| microsoft/Phi-4-mini-instruct | phi |  | 1.72 + 1.14 | 28.5 | 16/16 | 40/40 | 23 | 3.38 | 14/31 | fails |
| apodex/Apodex-1.0-4B-SFT | qwen35 |  | 1.94 + 1.18 | 13.9 | 16/16 | 40/40 | 22 | - | - | fails |
| Qwen/Qwen2.5-3B-Instruct | qwen3 |  | 1.5 + 0.58 | 24.2 | 15/16 | 38/40 | 22 | - | - | fails |
| ibm-granite/granite-4.2-3b | granite4d |  | 1.68 + 0.48 | 19.9 | 16/16 | 38/40 | 21 | 3.25 | 9/19 | fails |
| StandardThinking/StandardOne-3B | mistral3 |  | 1.63 + 0.75 | 28.3 | 13/16 | 29/40 | 20 | - | - | fails |
| ferry-el-kom/qwen3.8-4b-empero-base-Hermes-agentic-subagent-toolcalls | qwen35 |  | 1.94 + 1.18 | 15.2 | 9/16 | 23/40 | 19 | - | - | fails |
| PelaAI/KnowLine-4B-Gen5.5 | qwen35 |  | 1.94 + 1.18 | 13.5 | 16/16 | 36/40 | 19 | - | - | fails |
| unsloth/Llama-3.2-3B-Instruct | llama32 |  | 1.51 + 0.73 | 31.2 | 16/16 | 40/40 | 19 | 4.36 | 8/22 | fails |
| InternScience/Agents-A1-4B | qwen35 |  | 1.94 + 1.18 | 14.5 | 13/16 | 29/40 | 18 | - | - | fails |
| Remek/basal-omni-1.0-mini | gemma4 |  | 2.13 + 1.25 | 11.2 | 7/16 | 31/40 | 16 | - | - | fails |
| tiiuae/Falcon-H1-3B-Instruct | falcon-h1 |  | 1.51 + 0.31 | 13.7 | 8/16 | 30/40 | 16 | - | - | fails |
| NousResearch/Hermes-3-Llama-3.2-3B | llama |  | 1.51 + 0.73 | 30.6 | 16/16 | 40/40 | 16 | 3.59 | 15/36 | fails |
| Menlo/Jan-nano | qwen3 |  | 1.97 + 0.72 | 18.0 | 16/16 | 40/40 | 16 | - | - | fails |
| janhq/Jan-v3-4B-base-instruct | qwen3 |  | 1.98 + 0.72 | 18.4 | 16/16 | 40/40 | 16 | - | - | fails |
| Qwen/Qwen3-4B-Instruct-2507 | qwen3 |  | 1.97 + 0.72 | 22.6 | 16/16 | 40/40 | 16 | - | - | fails |
| Qwen/Qwen3-4B | qwen3 |  | 1.97 + 0.72 | 18.8 | 16/16 | 40/40 | 16 | - | - | fails |
| BAAI/AREX-Turbo | qwen35 |  | 1.94 + 1.18 | 14.0 | 12/16 | 37/40 | 15 | - | - | fails |
| mistralai/Ministral-3-3B-Reasoning-2512 | mistral3 |  | 1.63 + 0.75 | 27.1 | 16/16 | 36/40 | 13 | - | - | fails |
| XHToken/Spark-X2.6-4B | spark-block |  | 2.02 + 0.62 | 18.2 | 16/16 | 36/40 | 13 | - | - | fails |
| arcee-ai/AFM-4.5B | afm |  | 2.14 + 0.61 | 21.1 | 16/16 | 39/40 | 10 | - | - | fails |
| HuggingFaceTB/SmolLM3-3B | smollm3 |  | 1.52 + 0.49 | 25.3 | 16/16 | 40/40 | 9 | 2.54 | 7/13 | fails |
| h2oai/h2o-lightning-4b | qwen35 |  | 1.94 + 1.18 | 15.7 | 6/16 | 10/40 | 4 | - | - | fails |
| kakaocorp/kanana-2-3b-instruct | qwen3 |  | 1.53 + 0.61 | 21.1 | 12/16 | 30/40 | 3 | - | - | fails |
| chimbiwide/Gemma4NPC-E4B | gemma4 |  | 2.13 + 1.25 | 10.7 | 0/16 | 1/40 | 1 | - | - | fails |
| nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | dory |  | 1.78 + 0.62 | 8.1 | 0/16 | 0/40 | 0 | - | - | fails |
| Jackrong/Gemopus-4-E4B-it | gemma4 |  | 2.13 + 1.25 | 10.9 | 0/16 | 0/40 | 0 | - | - | fails |
| Nanbeige/Nanbeige4.1-3B | nanbeige |  | 1.66 + 0.79 | 26.1 | 0/16 | 0/40 | 0 | - | - | fails |
| Nanbeige/Nanbeige4.2-3B | nanbeige42 |  | 1.7 + 0.95 | 15.8 | 0/16 | 0/40 | 0 | - | - | fails |
| nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 | nemo-llama |  | 2.0 + 0.73 | 23.5 | 9/16 | 10/40 | 0 | - | - | fails |
| Jackrong/Qwen3.5-4B-Neo | qwen35 |  | 1.94 + 1.18 | 15.2 | 0/16 | 0/40 | 0 | - | - | fails |
| enfuse/smol-tools-4b-16k | qwen35 |  | 1.97 + 1.18 | 14.8 | 0/16 | 0/40 | 0 | - | - | fails |
