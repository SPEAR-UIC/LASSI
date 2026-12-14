# LASSI: LLM-based Automated Self-correcting pipeline for generating parallel Scientific Codes

![LASSI](/images/LASSI_logo_v0.png)

[![DOI](https://zenodo.org/badge/833799224.svg)](https://doi.org/10.5281/zenodo.24427205)

## What is LASSI?

LASSI translates parallel scientific GPU code between programming models with a large language model (LLM), and checks its own work. It asks the LLM for a translation, **compiles and runs** the result, and feeds every compiler or runtime error back to the LLM until the code works. This version translates between **CUDA** and **OpenMP with GPU offload**, and runs on ten applications from the [HeCBench](https://github.com/zjin-lcf/HeCBench) benchmark suite.

LASSI works with open models served locally (Ollama, LM Studio) and with hosted models through any OpenAI-compatible API. The paper evaluated four LLMs on an NVIDIA A100 and found that 80% of OpenMP-to-CUDA and 85% of CUDA-to-OpenMP translations produced the expected output.

## How It Works

For each translation, LASSI does the following (Section III of the paper):

0. **Check the environment.** The reference implementation in the *target* language is compiled and run, and its output is saved for comparison. This confirms that the compiler command and the machine work. If this step fails, LASSI stops.
1. **Build context.** A summary of programming-language knowledge for the target language (excerpts of the CUDA programming guide or the OpenMP reference card, in `lassi/prompt_dictionary.py`) is given to the LLM, which summarizes it ("self-prompting"). The LLM also describes the source code.
2. **Translate.** The language knowledge, the LLM's summary, the code description and a translation prompt are combined into one request.
3. **Compile, then self-correct.** If the code does not compile, the code and the compiler's error go back to the LLM with a request to fix it. This repeats until it compiles.
4. **Run, then self-correct.** If the compiled code fails at runtime, the same happens with the runtime error. This repeats until it runs.
5. **Save.** The generated code and a metadata file are written, including the program output and code-similarity scores against the reference.

All prompts are in [`lassi/prompt_dictionary.py`](lassi/prompt_dictionary.py).

### Optional extras

The defaults reproduce the paper (see [Reproducing the paper](#reproducing-the-paper)). These features were added afterwards and are **off unless you switch them on**:

| Feature | What it does |
|---|---|
| **LLM judge** (`--judge`) | After a translation compiles and runs, asks an LLM whether it is functionally equivalent to the reference, given both programs, their output and their runtimes. A practical screen, not a proof of correctness. |
| **Runtime records** (`--record-results`) | Appends one row per trial to a CSV: reference runtime, translated runtime and their ratio, number of self-corrections, outcome and the judge verdict. Also keeps, per trial, `environment.json`, `attempts.json` (the outcome and error of every attempt), each attempt's code and logs, and every LLM prompt and response. |
| **Repeated timing** (`--timing-repeats N`) | Times the reference and the translation N times each and reports the mean and standard deviation. The paper averaged 3 runs. The extra runs happen after the translation is finished, so they cannot change it. |
| **Repeated trials** (`--trials N`) | Repeats the whole pipeline, for example to compute pass@k. |
| **Self-correction limit** (`--max-self-corrections N`) | Gives up on a trial after N self-corrections. By default LASSI never gives up, as in the paper. |
| **Run timeout** (`--run-timeout S`) | Stops any program that runs longer than S seconds. |

## Repository Layout

- `LASSI_pipeline.ipynb`: the notebook front end. Edit one configuration cell and run.
- `run_lassi.py`: the command-line front end. It uses exactly the same code as the notebook.
- `lassi/`: the core package: `config.py` (all settings, with the paper's defaults), `pipeline.py`, `runner.py` (compile, execute, time), `metrics.py` (code similarity), `llm_backends.py`, `prompt_dictionary.py`
- `config.yaml.example`: template for your LLM connection settings (copy it to `config.yaml`, which git ignores)
- `source_apps.json`: the applications and their run parameters
- `translated_code/input_codes/HeCBench/`: the benchmark sources, one folder per application, in CUDA (`<app>-cuda_main.cu`) and OpenMP (`<app>-omp_main.cpp`)
- `translated_code/<llm_source>_<model>/`: where LASSI writes its output (created on first run, not tracked by git)
- `tests/`: automated tests, including the reproducibility check described under [Reproducing the Paper](#reproducing-the-paper)

## Benchmark Applications

| Category | Application | Lines (CUDA) | Run parameters |
|---|---|---|---|
| Math | matrix-rotate | 107 | `10000 1` |
| Math | jacobi | 235 | (none) |
| Language and kernel features | layout | 197 | `1` |
| Data compression and reduction | atomicCost | 116 | `1` |
| Machine learning | dense-embedding | 186 | `10000 8 1` |
| Simulation | pathfinder | 287 | `10000 1000 1000` |
| Search | bsearch | 279 | `10000 1` |
| Data encoding, decoding, or verification | entropy | 171 | `10000 1024 1` |
| Computer vision and image processing | colorwheel | 154 | `10000 8 1` |
| Bandwidth | randomAccess | 166 | `1` |

Run `python run_lassi.py --list-apps` to print this list. `entropy` includes a local header, `reference.h`; it stays in the application's source folder, is never modified, and the compiler is pointed at that folder, so only the main source file is translated.

## Getting Started

```bash
git clone https://github.com/SPEAR-UIC/LASSI.git
cd LASSI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9 or newer is required (tested with 3.12), on Linux.

### What you need to compile and run

| You want to translate | You need |
|---|---|
| **CUDA to OpenMP, on a GPU** (the paper's setup) | the [NVIDIA HPC SDK](https://developer.nvidia.com/hpc-sdk) (`nvc++`) and an NVIDIA GPU |
| **CUDA to OpenMP, on a CPU only** | just `g++` with OpenMP. Add `--cpu` (see [No GPU?](#no-gpu-run-on-a-cpu)) |
| **OpenMP to CUDA** | CUDA's `nvcc` and an NVIDIA GPU, because the generated CUDA program has to be run |

The default compiler commands are the paper's, for an A100 (compute capability 8.0):

- CUDA: `nvcc -std=c++14 -Xcompiler -Wall -arch=sm_80 -O3`
- OpenMP: `nvc++ -Wall -O3 -Minfo -mp=gpu -gpu=cc80`

For a different GPU change the `-arch` / `-gpu` flag and, if the compiler is not on your `PATH`, give its full path (`--compiler`, `--compiler-flags`). Your GPU's compute capability is printed by `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`; for example `8.9` means `-arch=sm_89` and `-gpu=cc89`.

### LLM backend setup

**1. Create your settings file.** Copy the template and fill in the part for the backend you use:

```bash
cp config.yaml.example config.yaml        # on Windows: copy config.yaml.example config.yaml
```

`config.yaml` is where LASSI looks for the LLM's address and credentials. It is listed in `.gitignore`, so it is not committed to git, which makes it a reasonable place for an API key (still, keep the file private). The notebook and the command line both read it automatically.

```yaml
openai_compatible:
  base_url: "https://api.openai.com/v1"
  api_key: "sk-..."                # paste your key between the quotes
```

**2. Choose the backend and model** for each run with `--llm-source` and `--model` on the command line, or `llm_source` and `model` in the notebook. Only the backend you choose is used.

| Backend | Who can use it | What you need |
|---|---|---|
| `ollama` (default) | Anyone with a local [Ollama](https://ollama.com) server | `ollama serve`, then `ollama pull <model>`. Set `ollama.host` only if the server is not local. |
| `lmstudio` | Anyone with [LM Studio](https://lmstudio.ai) | start its local server in the app; set `--model` to the model's name |
| `openai_compatible` | Anyone: OpenAI, vLLM, llama.cpp server, OpenRouter, an institutional gateway, ... | `openai_compatible.base_url` and `openai_compatible.api_key` in `config.yaml` |
| `argo` | Argonne National Laboratory staff only | `argo.url` (the gateway's streamchat URL) and `argo.username` (your Argonne username; it is not a secret) |

Where each setting comes from, highest priority first: a command-line flag (`--openai-url`, `--openai-api-key`, `--argo-url`, `--argo-username`, ...), then `config.yaml`, then an environment variable (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `LASSI_ARGO_URL`, `LASSI_ARGO_USERNAME`, `OLLAMA_HOST`), then the built-in default. Blank values in `config.yaml` are ignored. Use `--config FILE` (or the `LASSI_CONFIG` environment variable) to read a settings file from somewhere else.

Some models, such as OpenAI's reasoning models, reject a custom `temperature` or `top_p`; LASSI detects that, drops the parameter, and remembers it for the rest of the run.

## Running LASSI

### Quick start: your first translation

Run these from the repository folder (output is written to `translated_code/` under the folder you run from). This translates the small `layout` benchmark from CUDA to OpenMP, which takes under a minute. Pick **one** of the two:

```bash
# No NVIDIA GPU or compiler (CPU only): just needs g++ and an LLM backend from the table above
python run_lassi.py --app layout --source CUDA --target OMP --cpu \
    --llm-source openai_compatible --model gpt-4.1

# With an NVIDIA GPU and the HPC SDK: set the flags for YOUR GPU (here compute capability 8.9;
# the defaults are for an A100, see "What you need to compile and run")
python run_lassi.py --app layout --source CUDA --target OMP \
    --llm-source openai_compatible --model gpt-4.1 \
    --compiler-flags "-Wall -O3 -Minfo -mp=gpu -gpu=cc89"
```

Swap `--llm-source` and `--model` for the backend you set up (for Argonne staff: `--llm-source argo --model gpt4o`). When it finishes you will see `PIPELINE COMPLETED`, and the translated code and a metadata file are in the output folder (see [Output](#output)). Add `--quiet` to hide the long prompts and LLM replies and show only the progress.

### Command line

```bash
# The paper's pipeline, CUDA -> OpenMP, with a local Ollama model
python run_lassi.py --app layout --source CUDA --target OMP \
    --llm-source ollama --model codestral:22b-v0.1-q8_0

# The same through any OpenAI-compatible endpoint (address and key come from config.yaml)
python run_lassi.py --app layout --llm-source openai_compatible --model gpt-4.1

# Everything on: judge, records, 3 timed runs, up to 5 trials, give up after 15 self-corrections
python run_lassi.py --app layout --llm-source ollama --model codestral:22b-v0.1-q8_0 \
    --judge --record-results --timing-repeats 3 --trials 5 --max-self-corrections 15
```

`python run_lassi.py --help` lists every option. The exit status is 0 if every trial produced working code.

### Notebook

Open `LASSI_pipeline.ipynb` (`jupyter lab`), edit the configuration cell, and run the cells top to bottom. It builds the same `Config` that the command line does.

### No GPU? Run on a CPU

OpenMP code with `target` pragmas also runs on a CPU, where the offload regions fall back to the host. CUDA code cannot run without a GPU, but LASSI only *reads* the CUDA source when translating **to** OpenMP, so that direction needs no GPU or NVIDIA compiler:

```bash
python run_lassi.py --app matrix-rotate --source CUDA --target OMP --cpu \
    --llm-source ollama --model codestral:22b-v0.1-q8_0 --max-self-corrections 3
```

`--cpu` compiles with `g++ -fopenmp -O3` (tested with GCC 13), not `nvc++`. Runtimes measured this way are CPU runtimes and are **not comparable** with the paper's A100 numbers; the mode is for trying LASSI out and for checking correctness. `--max-self-corrections 3` is optional (the paper's default never gives up), but it is a good idea on a first try so that a model that keeps producing code `g++` rejects does not loop forever. LLMs sometimes write OpenMP pragmas that `g++` rejects, and fixing those is what the self-correction loop is for.

**Which applications to try on a CPU.** How long the reference programs take at the default parameters (measured on a 22-core workstation; yours will differ): `bsearch`, `colorwheel`, `layout`, `dense-embedding` and `matrix-rotate` finish in under a second, and `randomAccess` in about 4 seconds. `atomicCost` (about 1 minute), `jacobi` (several minutes) and `pathfinder` (over a minute) are slow. For a first run use `matrix-rotate`, the smallest application, or `layout`. For the slow three, use `--exe-params` with smaller values (and `--run-timeout`) to keep them quick.

### Output

Each run writes to `translated_code/<llm_source>_<model>/promptset_<SOURCE>_to_<TARGET>/`:

- the generated source file, `<app>-<source>_main_translatecode_<TARGET>_exp<label>.<ext>`, and its compiled executable
- a `metadata_...txt` file: the configuration, the code-similarity scores, the program output of the reference and of the translation, their runtimes, and the number of self-corrections

The metadata file name includes a timestamp, but the code and executable names do not: **running the same app, model and `--experiment` label again overwrites the previous code.** Copy a result you want to keep, or use `--experiment <label>` to give each run its own name.

With `--record-results` there is also a results CSV (`<app>_<source>2<target>_lassi_results.csv`) and, per trial, a `records/<...>_Trial<N>__<time>/` folder with `environment.json`, `attempts.json`, the code and logs of every attempt, and `llm_calls/call_NNNN/` with each prompt and response.

## Reproducing the Paper

The code that accompanies the paper is archived as release [`v1.0.0`](https://github.com/SPEAR-UIC/LASSI/releases/tag/v1.0.0):

| Paper | Release | Archive (DOI) |
|---|---|---|
| Dearing et al., LLMxHPC at IEEE CLUSTER 2024 | [`v1.0.0`](https://github.com/SPEAR-UIC/LASSI/releases/tag/v1.0.0) | [10.5281/zenodo.24427206](https://doi.org/10.5281/zenodo.24427206) |

To reproduce the paper, check out that tag (`git checkout v1.0.0`) or download the archive. The DOI in the badge at the top, [10.5281/zenodo.24427205](https://doi.org/10.5281/zenodo.24427205), always resolves to the latest LASSI release.

With no optional flags, LASSI uses the settings of the paper (Dearing et al., LLMxHPC at IEEE CLUSTER 2024): the language-knowledge context and self-prompting, the prompts of Tables I to III, compile commands for an A100, the original code's sampling settings (temperature 0.2, and `top_p` 0.9 for Ollama), and self-correction until the code compiles and runs, with no limit.

- **Models (Table V):** GPT-4 Large through an API; Codestral 22B (8-bit), WizardCoder 33B (8-bit) and DeepSeek Coder v2 16B (F16), served with Ollama. Context windows: 32,768, 16,384 and 163,840 tokens respectively (`--num-ctx`).
- **Hardware:** NVIDIA A100 GPUs. Reported runtimes are the average of 3 executions: use `--timing-repeats 3`, with `--record-results` to keep the numbers.
- **The metrics in the paper's tables:** `Runtime`, `Ratio` (reference runtime divided by translated runtime) and `Self-corr` appear in the results CSV as `lassi_runtime_s`, `lassi_execute_ratio` and `lassi_selfcorrections`. The code-similarity scores are in each run's metadata file.
- **Non-determinism:** LLM output varies from run to run, so a single run will not reproduce a table cell exactly.

To check that the defaults still match the original, run `python tests/test_reproducibility.py` (it needs only `g++`). It runs the original notebook, kept in `tests/legacy/`, and the current code side by side with a scripted stand-in for the LLM, and requires that every prompt, in order, and the generated code are identical.

## Adding an Application

1. Put the sources in `translated_code/input_codes/HeCBench/<app>/` as `<app>-cuda_main.cu` and `<app>-omp_main.cpp`. HeCBench nests these as `src/<app>-cuda/main.cu`, so rename the main file. Any header the program includes goes in the same folder and is included by file name only.
2. Add the application to `source_apps.json`: its `app_folder`, the `app_params` (the program's command-line arguments), and `code_lines`.
3. Run it with `--app <app>`.

LASSI translates only the main source file. The compiler is given the application's source folder as an include path, so a header such as `entropy/reference.h` is found no matter where the generated file is written.

## Related Projects

LASSI is the first in a family of tools from the SPEAR research group for LLM-based automated refactoring of parallel scientific GPU code:

- **LASSI** (this repository): translating code between parallel programming models, with a compile-and-run self-correction loop.
- [**LASSI-EE**](https://github.com/SPEAR-UIC/LASSI-EE): uses the same loop to refactor code for energy efficiency, using GPU power measurements and an LLM judge. Published at EESP '26 (SC26 Workshops); see [Citation](#citation).
- [**LASSI-Verify**](https://github.com/SPEAR-UIC/LASSI-Verify): replaces the LLM judge with empirical verification tiers, to check that a refactored kernel is equivalent to the original. Published at Correctness '26 (SC26 Workshops); see [Citation](#citation).

## Citation

If you use LASSI in your work, please cite:

> M. T. Dearing, Y. Tao, X. Wu, Z. Lan, and V. Taylor, "LASSI: An LLM-based Automated Self-Correcting Pipeline for Translating Parallel Scientific Codes," in *International Workshop on Large Language Models and HPC (LLMxHPC), IEEE International Conference on Cluster Computing (CLUSTER) Workshops*, 2024. DOI: [10.1109/CLUSTERWorkshops61563.2024.00029](https://doi.org/10.1109/CLUSTERWorkshops61563.2024.00029). Pre-print: [arXiv:2407.01638](https://arxiv.org/abs/2407.01638).

See [`CITATION.cff`](CITATION.cff) for a machine-readable version.

If you use the related tools, please also cite the corresponding paper:

> M. T. Dearing, Y. Tao, X. Wu, Z. Lan, and V. Taylor, "LASSI-EE: LLM-based automated refactoring of parallel scientific codes for energy efficiency," in *Proceedings of the 3rd International Workshop on Energy Efficiency with Sustainable Performance (EESP '26)*, held with SC26: The International Conference for High Performance Computing, Networking, Storage and Analysis, Nov. 2026. DOI: [10.1109/SCW72768.2026.00196](https://doi.ieeecomputersociety.org/10.1109/SCW72768.2026.00196).

> M. T. Dearing, X. Wu, Z. Lan, and V. Taylor, "LASSI-Verify: Adaptive empirical verification of LLM-generated parallel scientific code transformations," in *Proceedings of the 10th International Workshop on Software Correctness for HPC Applications (Correctness '26)*, held with SC26: The International Conference for High Performance Computing, Networking, Storage and Analysis, Nov. 2026. DOI: [10.1109/SCW72768.2026.00051](https://doi.ieeecomputersociety.org/10.1109/SCW72768.2026.00051).

**Contact:** Matthew T. Dearing, University of Illinois Chicago, mdear2 (at) uic.edu

## License

LASSI is released under the Apache License 2.0; see [`LICENSE`](LICENSE). The HeCBench sources in `translated_code/input_codes/` retain their original licenses.
