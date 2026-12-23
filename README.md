# nityaa

*Estimated reading time: about 14 minutes.*

Nityaa takes inspiration from Goddess Parvati, revered in Hindu traditions, and from the Sanskrit feminine form **nityā (नित्या)**, commonly glossed as “eternal” or “perpetual.” The name evokes constancy and enduring presence; interpretations and associations can vary across texts and traditions.

<div align="center">
  <img src="parvathi.png" alt="Parvathi project logo" width="100">
</div>

**A fine-tuned language model with 13 selectable personas for warmer, more distinctive conversations.**

## Table of contents

- [Introduction](#introduction)
- [Motivation](#motivation)
- [How it works](#how-it-works)
- [Personas and topic coverage](#personas-and-topic-coverage)
- [Techniques and configuration](#techniques-and-configuration)
- [Significance](#significance)
- [Benefits](#benefits)
- [Learnings](#learnings)
- [Get started](#get-started)
- [Repository guide](#repository-guide)
- [FAQs](#faqs)
- [Glossary](#glossary)
- [Conclusion](#conclusion)
- [References](#references)

## Introduction

Nityaa is an end-to-end learning project for adapting and running a small instruction-following language model. It fine-tunes the Llama 3.2 3B Instruct base model on conversational examples, exports a compact GGUF model, and serves it locally through Ollama.

- **One model, multiple voices:** choose among 13 personas—such as an engineer, physicist, or teacher—to guide how the model responds.
- **Separate roles for data and prompts:** training conversations teach response patterns; persona system prompts steer the voice at runtime.
- **A complete workflow:** explore data preparation, fine-tuning, quantized export, local serving, and an interactive terminal client.

The goal is not to make 13 separate models. One exported model is steered by the selected persona's system prompt for each conversation.

## Motivation

General-purpose assistants can sound similar regardless of the topic. Nityaa explores whether a clear conversational role and examples of natural dialogue can make responses feel more tailored while keeping the interaction simple to run:

- a curious voice for science and discoveries;
- a practical voice for everyday problems; or
- a supportive voice for learning and reflection.

These are design goals, not guarantees of accuracy or a measured improvement over the base model.

## How it works

1. **Prepare examples:** conversations are stored as JSON Lines in [`custom_personas.jsonl`](./custom_personas.jsonl). Each line contains a `messages` list with role/content entries.
2. **Check and format data:** [`data_sanity_checker.py`](./data_sanity_checker.py) checks basic JSONL structure. The notebook applies the base model's chat template and shuffles the examples.
3. **Fine-tune:** [`nityaa.ipynb`](./nityaa.ipynb) loads the base model in 4-bit form, adds LoRA adapters, and trains with TRL on a hosted Colab GPU.
4. **Export:** the notebook merges and exports a `Q4_K_M` GGUF model, then copies it to Google Drive when running in Colab.
5. **Serve and chat:** Ollama loads the GGUF using [`models/Modelfile`](./models/Modelfile). [`models/chat.py`](./models/chat.py) reads persona prompts, sends messages to Ollama's local API, and streams replies to the terminal.

Training conversations and runtime persona prompts are separate inputs: the notebook uses `custom_personas.jsonl`, while the chat client reads [`models/personas.json`](./models/personas.json). [`topics.txt`](./topics.txt) offers ideas for creating or extending examples; the notebook does not load it automatically.

## Personas and topic coverage

The current `custom_personas.jsonl` contains 2,925 conversation records, with 225 records for each persona. Its records do not have topic labels, so the topics below are representative themes from the shared conversation collection and the companion [`topics.txt`](./topics.txt), not an exact or exclusive per-persona assignment. Themes overlap across personas; the role descriptions come from [`models/personas.json`](./models/personas.json).

| Persona | Role | Representative training themes |
| --- | --- | --- |
| **Alice** | Practical, curious engineer | Everyday problem-solving; technology; career challenges; learning skills; decisions under uncertainty. |
| **Bob** | Inquisitive physicist | Science in everyday life; curiosity and discoveries; thought experiments; future possibilities; misconceptions. |
| **Carol** | Precise, approachable mathematician | Explaining complex ideas; friendly debates; decisions under uncertainty; mistakes and lessons; problem-solving. |
| **Dan** | Pragmatic economist | Money and value; personal choices; career challenges; work-life balance; decisions and trade-offs. |
| **Elizabeth** | Curious chemist | Everyday science; unexpected discoveries; misconceptions; sustainability; learning through experience. |
| **Frank** | Evidence-minded historian | Historical lessons; cultural perspectives; ethical choices; personal experiences; future possibilities. |
| **Grace** | Observant geographer | Travel and places; cultural differences; sustainability; science in daily life; historical perspectives. |
| **Harry** | Imaginative artist | Art and creative expression; unconventional thinking; emotions; constructive feedback; personal reflections. |
| **Ian** | Expressive musician | Music and creative expression; learning hobbies; relationships and communication; personal experiences; creativity. |
| **Jessica** | Perceptive writer | Personal experiences; emotions; relationships and communication; creativity; constructive feedback. |
| **Kate** | Linguist and orator | Language and communication; cultural differences; friendly debates; small talk; constructive feedback. |
| **Luke** | Patient, approachable teacher | Learning skills; explaining complex ideas; common life challenges; mistakes and lessons; encouragement. |
| **Mark** | Experienced, people-minded CEO | Career growth; professional challenges; decisions under uncertainty; work-life balance; motivation. |

## Techniques and configuration

| Technique | How this project uses it |
| --- | --- |
| 4-bit loading | Loads the base model in reduced precision to lower GPU memory use during fine-tuning. |
| LoRA / PEFT | Adds trainable low-rank adapters to selected attention and MLP projection layers instead of updating all base-model weights. |
| Supervised fine-tuning | Uses TRL's `SFTTrainer` to train from conversation examples formatted with the model's chat template. |
| Gradient checkpointing | Uses Unsloth's checkpointing option to trade extra computation for lower activation-memory use. |
| GGUF quantization | Exports the trained model using the `Q4_K_M` quantization method for local Ollama inference. |
| Prompt-based personas | Applies the chosen system prompt at chat time, allowing one model to take on different conversational styles. |

### Training settings in the notebook

These are the defaults in [`nityaa.ipynb`](./nityaa.ipynb); adjust them only when you understand the quality, runtime, and memory trade-offs.

| Setting | Default | What it controls |
| --- | --- | --- |
| `max_seq_length` | 2,048 tokens | Maximum formatted training sequence length. |
| LoRA `r` / `lora_alpha` | 16 / 16 | Adapter rank and scaling configuration. The common scaling ratio is `alpha / r = 16 / 16 = 1`. |
| `per_device_train_batch_size` | 4 | Examples processed per device in one micro-batch. |
| `gradient_accumulation_steps` | 4 | Micro-batches accumulated before an optimizer update. |
| Effective batch size | 16 examples | `4 examples/device × 4 accumulation steps × 1 GPU = 16 examples/update` for the shown single-GPU run. |
| `max_steps` | 220 | Maximum optimizer updates; the notebook estimates about 20 minutes for training on a free T4 GPU. |
| `learning_rate` | `2e-4` | Step size used to update the trainable parameters. |
| `warmup_steps` | 15 | Initial steps used to ramp up the learning rate. |
| `optim` | `adamw_8bit` | Memory-efficient 8-bit AdamW optimizer. |
| `fp16` / `bf16` | Selected by GPU support | Uses the supported reduced-precision training mode. |
| `logging_steps` | 10 | Reports training metrics every ten steps. |
| Shuffle seed | 42 | Makes the dataset shuffle order repeatable. |

### Inference settings

[`models/Modelfile`](./models/Modelfile) sets the default system prompt and generation parameters. The chat client also sends the same sampling values in its API request.

| Setting | Default | Effect |
| --- | --- | --- |
| `num_ctx` | 4,096 tokens | Context window configured for Ollama; this is distinct from the notebook's 2,048-token training sequence length. |
| `temperature` | 0.85 | Controls variation in generated responses; higher values tend to be more varied. |
| `min_p` | 0.05 | Filters out candidate tokens with very low probability relative to the most likely token. |
| `repeat_penalty` | 1.12 | Discourages repetitive token sequences. |
| `stop` | End-of-turn marker | Stops generation at the model's end-of-turn marker. |
| Streaming | Enabled in `chat.py` | Displays generated text incrementally as it arrives. |

## Significance

Nityaa demonstrates a practical model-adaptation lifecycle in a small, inspectable repository. The reader can trace how a conversation becomes training text, how a subset of parameters is adapted, how the result is packaged for inference, and how system prompts shape a local chat experience. This makes the project useful for experimentation and learning—not a claim that fine-tuning alone guarantees safer, more factual, or human-level responses.

## Benefits

- Explore different conversational styles without maintaining a separate model for every persona.
- Use a hosted GPU for fine-tuning, then run the exported model locally with Ollama.
- Follow a visible workflow from data checks and training through quantization and interactive inference.
- Adapt the project by editing the training examples, topic ideas, or persona definitions.
- Keep inference available through a local Ollama service after the model file has been downloaded.

Persona prompts guide tone and framing; they do not guarantee factual accuracy, expertise, or identical behavior across topics. Review generated responses as you would any model output.

## Learnings

This project is useful for learning how to:

- shape and validate conversational training data;
- apply parameter-efficient fine-tuning to an instruction model;
- monitor training and export a quantized model;
- connect a local model server to a small interactive client; and
- separate training data, inference prompts, and model-serving configuration.

## Get started

For the full walkthrough—including connecting to Colab, preparing Drive data, training, exporting, and running the local chat client—see [SETUP.md](./SETUP.md). The shorter training-focused guide is [QUICKSTART.md](./QUICKSTART.md).

1. From the repository root, run `python data_sanity_checker.py` to check the included dataset's basic structure.
2. Follow [SETUP.md](./SETUP.md) to connect to Colab, upload the JSONL file to Drive, and run the notebook top to bottom.
3. Download the exported GGUF model into `models/`, then follow the local Ollama steps in [SETUP.md](./SETUP.md).

Training and exporting take longer than the notebook's approximate 20-minute training estimate alone; see [QUICKSTART.md](./QUICKSTART.md) for timing and recovery notes.

> **Data note:** the fine-tuning workflow uploads training data to Google Drive and processes it in Colab. Use data you are permitted to upload, and avoid including private or sensitive conversations.

## Repository guide

| Resource | What it is for |
| --- | --- |
| [SETUP.md](./SETUP.md) | Complete screenshot-guided setup and local run instructions. |
| [QUICKSTART.md](./QUICKSTART.md) | Concise Colab fine-tuning steps, timing notes, and output locations. |
| [nityaa.ipynb](./nityaa.ipynb) | Main notebook for GPU detection, data loading, fine-tuning, and GGUF export. |
| [nityaa.py](./nityaa.py) | Script version of the notebook workflow, marked into cells for interactive use. |
| [custom_personas.jsonl](./custom_personas.jsonl) | Conversation examples used as the notebook's training data. |
| [data_sanity_checker.py](./data_sanity_checker.py) | Checks that each data line parses as JSON and has a `messages` list with at least two entries. Run it from the repository root with `python data_sanity_checker.py`. |
| [topics.txt](./topics.txt) | Topic ideas for writing or expanding training conversations; not read automatically by the notebook. |
| [models/personas.json](./models/personas.json) | The 13 selectable persona names and their system prompts. |
| [models/chat.py](./models/chat.py) | Terminal chat client that selects personas and streams responses from Ollama. |
| [models/chat.ps1](./models/chat.ps1) | PowerShell helper for installing the client dependency and launching the chat client from `models/`. |
| [models/requirements.txt](./models/requirements.txt) | Python dependency for the chat client. |
| [models/Modelfile](./models/Modelfile) | Ollama model configuration, including context length and generation parameters. |
| [models/ollama-docker.ps1](./models/ollama-docker.ps1) | Starts the Ollama Docker container and mounts the local `models/` directory. |
| [models/nityaa-docker.ps1](./models/nityaa-docker.ps1) | Creates the `nityaa` Ollama model from the mounted Modelfile. |
| [parvathi.png](./parvathi.png) · [namaste.png](./namaste.png) | Project logo images. |

The exported `models/nityaa-Q4_K_M.gguf` file is a large model artifact; follow [SETUP.md](./SETUP.md) to generate or download it and place it in the expected location.

## FAQs

### Do I need to fine-tune the model before chatting?

You need a compatible `nityaa-Q4_K_M.gguf` file in `models/` before creating the Ollama model. Follow the export steps in [SETUP.md](./SETUP.md) to produce or download it.

### Does the notebook run entirely on my computer?

No. The documented fine-tuning workflow uses a hosted Google Colab GPU and Google Drive. The exported GGUF can then be run locally with Ollama.

### What format should my training data use?

Use JSONL: one JSON object per line, with a `messages` list containing chat messages. The included checker confirms valid JSON and at least two messages per record; it does not verify every role, content, or training suitability. Run it before uploading your data.

### Does `topics.txt` affect training?

No. It offers conversation topic ideas, but the notebook loads `custom_personas.jsonl` directly. Add examples based on those ideas to your JSONL file if you want them included in training.

### Can I change a persona or add my own?

Yes. Edit or add entries in `models/personas.json`; each entry has a `name` and a `system` prompt. The chat client lists available names when it starts.

### Why are persona prompts separate from the training data?

The JSONL file supplies examples to fine-tune on; `personas.json` supplies runtime system prompts. The prompts do not create separate model weights, and the topic list is not automatically merged into the dataset.

### How do I switch personas or quit?

At the chat prompt, enter `switch` to choose another persona; switching starts a fresh conversation. Enter `exit` to quit.

### How long does setup take?

The 220 training steps are estimated at about 20 minutes on a free T4 GPU. Package installation, base-model download, and export add time; see [QUICKSTART.md](./QUICKSTART.md) for planning notes.

### What local hardware does the provided Docker workflow expect?

The PowerShell launcher requests NVIDIA GPU access through Docker. Follow the prerequisites in [SETUP.md](./SETUP.md), including Docker Desktop GPU support.

### What does the data checker validate?

It checks that each non-empty line parses as JSON and that its `messages` value is a list with at least two entries. It does not validate message roles or guarantee that examples are high quality.

## Glossary

### Data and conversation

| Term | Meaning |
| --- | --- |
| **Persona** | A name and system prompt that guide the model's conversational role or style. |
| **System prompt** | Instruction text that sets the assistant's behavior; here it comes from the selected persona entry. |
| **JSONL** | JSON Lines: a text file containing one independent JSON object per line. |
| **`messages`** | A list of conversation entries, typically containing a `role` and `content`, which the notebook formats for training. |
| **Chat template** | The base model's required format for marking speakers, message boundaries, and turns. |
| **Tokenizer** | The component that converts text to tokens the model can process and converts output tokens back to text. |
| **Token** | A model-sized unit of text; it may be a whole word, part of a word, or punctuation. |
| **Context window** | The maximum token span the model can consider for a request; configured as `num_ctx 4096` in the Ollama Modelfile. |
| **BOS / EOS / end-of-turn token** | Special markers for sequence or turn boundaries. The Modelfile stops generation at the model's end-of-turn marker. |
| **CUDA** | NVIDIA's GPU computing platform; the notebook checks whether PyTorch can use CUDA and reports the available GPU. |
| **`load_dataset`** | The Datasets library function used to read the JSONL file as a training split. |
| **Dataset mapping** | The notebook's `.map(...)` step transforms each messages list into a formatted `text` example. |
| **Dataset concatenation** | `concatenate_datasets(...)` combines formatted datasets into the training dataset; the current notebook supplies one dataset. |
| **Shuffle seed** | A fixed value (`42`) used to make the dataset's shuffle order repeatable. |

### Fine-tuning and optimization

| Term | Meaning |
| --- | --- |
| **Base model** | The pretrained Llama 3.2 3B Instruct model that the notebook adapts. |
| **Fine-tuning** | Continuing training of a pretrained model on task- or style-specific examples. |
| **SFT** | Supervised fine-tuning: training on examples that pair conversations or prompts with desired text. |
| **TRL `SFTTrainer`** | The Hugging Face TRL trainer used to run supervised fine-tuning in the notebook. |
| **PEFT** | Parameter-Efficient Fine-Tuning: methods that update a smaller number of parameters than full-model training. |
| **LoRA** | Low-Rank Adaptation, a PEFT method that learns low-rank updates to selected model layers. |
| **LoRA rank (`r`)** | The rank of the trainable low-rank matrices; the notebook sets `r = 16`. |
| **LoRA alpha (`lora_alpha`)** | A scaling parameter for LoRA updates; the notebook sets it to 16. With the common `alpha / r` scaling, `16 / 16 = 1`. |
| **Target modules** | The model projections that receive LoRA adapters: query, key, value, output, gate, up, and down projections. |
| **Effective batch size** | Examples accumulated for one optimizer update: `per_device_train_batch_size × gradient_accumulation_steps × GPU_count`; here `4 × 4 × 1 = 16`. |
| **Micro-batch** | The per-device group processed in one pass; this notebook sets it to four examples. |
| **Gradient accumulation** | Combines gradients from several micro-batches before an optimizer update, increasing the effective batch size without holding all examples in memory at once. |
| **Gradient checkpointing** | Saves memory by recomputing selected activations during backpropagation, at the cost of extra computation. |
| **Learning rate** | The step size for parameter updates; configured as `2e-4` (0.0002). |
| **Warmup steps** | Initial optimizer steps that ramp the learning rate up; configured as 15. |
| **Optimizer (`adamw_8bit`)** | The algorithm and 8-bit optimizer state format used to update trainable parameters. |
| **FP16 / BF16** | Reduced-precision number formats. The notebook chooses between them based on GPU support. |
| **Training step / `max_steps`** | An optimizer update; training is capped at 220 steps in the default configuration. |
| **Epoch** | One pass through the training dataset. Because the notebook sets `max_steps`, training can stop based on update count rather than a fixed epoch count. |
| **Training loss** | A measure of prediction error on training batches; decreasing loss alone does not prove good generalization. |
| **Sequence length** | Maximum formatted training example length, set to `max_seq_length = 2048` tokens. |
| **`logging_steps`** | How often training metrics are reported; configured as every ten steps. |
| **`output_dir`** | Directory used by the trainer for intermediate outputs; set to `outputs/`. |

### Export and inference

| Term | Meaning |
| --- | --- |
| **Inference** | Using a trained model to generate responses. |
| **Quantization** | Reducing weight precision to reduce storage and runtime memory, with possible quality trade-offs. |
| **GGUF** | A model file format used by local inference tools such as Ollama. |
| **Q4_K_M** | The selected GGUF quantization type. It uses a 4-bit-oriented mixed quantization scheme; it does not mean every stored value is exactly four bits. |
| **Ollama Modelfile** | A recipe for loading a model file and setting defaults such as context length, stop tokens, and sampling parameters. |
| **Temperature** | Sampling control (`0.85` here); higher values generally increase response variation. |
| **`min_p`** | Sampling filter (`0.05` here) that removes candidates whose probability is too small relative to the most likely token. |
| **Repeat penalty** | Sampling setting (`1.12` here) that discourages repeated text. |
| **Stop token** | The model's end-of-turn marker, which tells Ollama when a response turn is complete. |
| **Streaming** | Sending generated output in chunks so the chat client can display it before the full response is finished. |
| **OpenAI-compatible API** | The local HTTP interface used by the Python chat client to send chat-completion requests to Ollama. |
| **Docker bind mount** | Makes the host's `models/` directory available inside the Ollama container at `/models`, where the Modelfile expects the GGUF. |

## Conclusion

Nityaa brings together data preparation, LoRA-based fine-tuning, quantized export, and local persona-driven chat in one approachable project. Start with the setup guide, inspect the linked assets as you go, and adapt the data and prompts to explore how fine-tuning and inference configuration shape a model's voice. Treat the output as an experiment: validate examples, check responses, and change one setting at a time to understand its effect.

## References

- [Llama 3.2 3B Instruct base model used by the notebook](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-bnb-4bit)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Unsloth documentation](https://docs.unsloth.ai/)
- [TRL supervised fine-tuning trainer](https://huggingface.co/docs/trl/sft_trainer)
- [Ollama documentation](https://docs.ollama.com/)

[Back to top](#nityaa)

<div align="center">
  <img src="namaste.png" alt="Namaste project logo" width="100">
</div>
