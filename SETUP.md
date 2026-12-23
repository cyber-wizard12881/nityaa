# Nityaa setup guide

This guide covers fine-tuning the model in Google Colab, downloading the exported model, and running it locally with Ollama.

## Fine-tune the model

### Before you start

- Install VS Code with the **Python** and **Jupyter** extensions, and the **Google Colab** extension.
- Sign in to Google in VS Code when prompted. Fine-tuning uses a hosted Colab runtime; a local Python kernel is not suitable for this notebook.
- Have a Google Drive account and a GPU runtime available. The notebook trains for 220 steps (about 20 minutes on a free T4 GPU); installing packages, downloading the base model, and exporting take additional time.
- The repository includes `custom_personas.jsonl`. If you use your own data, each JSONL line must be an object with a `messages` list.

### 1. Connect the notebook to a Colab GPU

- Open [nityaa.ipynb](./nityaa.ipynb) in VS Code.
- Select **Select Kernel** → **Python Environments...** → **Colab** → **New Colab Server**.
- Choose **GPU** when asked to select a runtime type, then wait for the notebook to connect.
- Run the first cell. It should report `True` and a GPU name. If it reports `False` or `CPU`, reconnect to a GPU runtime before continuing.

Screenshots: ![001](001.png), ![002](002.png), ![003](003.png), ![004](004.png), ![005](005.png).

### 2. Upload the training data to Google Drive

- In Google Drive, create `My Drive/AI_Models` if it does not already exist.
- Upload the repository's `custom_personas.jsonl` to that folder. The notebook expects it at `My Drive/AI_Models/custom_personas.jsonl`.
- Keep the filename unchanged, or update the `jsonl_path` in the notebook to match your file.

Screenshot: ![006](006.png).

### 3. Run notebook setup and prepare the data

- In the notebook, select **Run All** to execute cells in order. Alternatively, run each cell from top to bottom.
- Authorize the Google Drive mount when prompted. The notebook checks that the JSONL file exists and then installs its training packages.
- Wait for the base model to download and load, then for the data to be formatted. Confirm the notebook reports a non-zero number of training conversations.
- Keep the Colab runtime connected throughout setup, training, and export.

Screenshots: ![007](007.png), ![008](008.png), ![009](009.png).

### 4. Train and export the model

- Let `trainer.train()` finish all 220 steps. Training progress and loss values appear below the cell; do not disconnect the runtime while it is running.
- Run the export cells after training completes. They save a `Q4_K_M` GGUF model and copy it to `My Drive/AI_Models/nityaa-Q4_K_M.gguf`.
- Wait for the final cell to report the saved path, then download `nityaa-Q4_K_M.gguf` from Google Drive to your computer. The file is about 1.9 GB, so allow time and disk space for the download.
- Place the downloaded file in the repository's `models` folder, keeping the exact name `nityaa-Q4_K_M.gguf`.

Screenshots: ![010](010.png), ![011](011.png), ![012](012.png), ![013](013.png), ![014](014.png), ![015](015.png), ![016](016.png).

## Run the model locally

The included PowerShell scripts run Ollama in Docker and expect an NVIDIA GPU with Docker Desktop GPU support.

1. Install and start [Docker Desktop](https://www.docker.com/products/docker-desktop/) with WSL 2 and NVIDIA GPU support enabled.
2. Open PowerShell at the repository root, create a Python virtual environment, and install the chat client's dependency:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r .\models\requirements.txt
   ```

3. In the same PowerShell window, start the Ollama container from the `models` folder:

   ```powershell
   Set-Location .\models
   .\ollama-docker.ps1
   ```

   Leave this window open while chatting.

4. Open a second PowerShell window at the repository root and create the Ollama model:

   ```powershell
   Set-Location .\models
   .\nityaa-docker.ps1
   ```

5. Open another PowerShell window at the repository root, activate the environment, and start the persona chat:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   Set-Location .\models
   python .\chat.py
   ```

6. When prompted, enter one of the listed persona names (for example, `Alice`) and then type your message. Keep entering messages to continue the conversation. Type `switch` to choose a different persona; this starts a fresh conversation. Type `exit` to quit.

The example below shows a response, switching from Alice to Bob, and exiting the chat.

![017](017.png)