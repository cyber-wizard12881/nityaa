# Quick start: Nityaa persona fine-tuning

## Before you start

- Open [nityaa.ipynb](./nityaa.ipynb) in VS Code and connect its notebook kernel to a hosted Google Colab runtime. Do not use a local kernel for the Colab workflow.
- Select a GPU runtime if available. The first notebook cell should report CUDA as available and show a GPU name.
- Have `custom_personas.jsonl` ready. It should contain one JSON object per line, with a `messages` list in each object. For the most reliable VS Code workflow, upload it through Google Drive's web interface to `MyDrive/AI_Models` before starting.
- Allow enough time for package installation, model download, training, and GGUF export. The notebook's 220 training steps are estimated at about 20 minutes on a free T4; setup and export take additional time, and actual durations vary.

## Run the notebook

1. Use **Run All** from the top of the notebook. Cells run in order; don't start the training or export cells before their setup cells have completed.
2. Authorize Google Drive when prompted. Upload `custom_personas.jsonl` through the Google Drive website to `MyDrive/AI_Models/` before running the notebook; VS Code does not reliably support Colab's `files.upload()` picker. The notebook checks that the file exists and reports the required Drive path if it is missing.
3. Let the dependency installation and model-loading cells finish. These can take several minutes, especially on a fresh runtime.
4. Wait for `trainer.train()` to finish. Keep the Colab runtime connected while training and exporting; this notebook does not guarantee that interrupted training can be resumed.
5. The export cells create a quantized GGUF model and, on Colab, copy it to `MyDrive/AI_Models/nityaa-Q4_K_M.gguf`. Confirm the final cell reports the saved path.

## If you only have about 20 minutes

The 20-minute estimate applies to training alone, not the entire notebook. Installing packages, downloading the model, and exporting GGUF all add time, so a 20-minute total VM window is not a reliable allowance for a complete run. Running cells individually does not reduce the work; it is useful for troubleshooting, but the recommended execution order is top to bottom.

For a short smoke test, lower `max_steps` in the training-arguments cell before starting. That can confirm the pipeline works, but it is not equivalent to completing the configured 220-step training run. For a full run, reserve more time and avoid disconnecting the runtime until the export has finished.

## Output and recovery

- Input data: `MyDrive/AI_Models/custom_personas.jsonl`
- Exported model: `MyDrive/AI_Models/nityaa-Q4_K_M.gguf`
- Intermediate training files are written to the runtime's `outputs/` directory. Do not assume they survive a runtime disconnect.
- To run locally instead, use a local Python/Jupyter environment with the required dependencies. The export cell retains a local-output path, but the notebook's Drive and file-upload cells are Colab-specific.
