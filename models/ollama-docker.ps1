$modelsPath = (Get-Location).Path
docker run -d --gpus=all --mount "type=volume,source=ollama,target=/root/.ollama" --mount "type=bind,source=$modelsPath,target=/models" -p 11434:11434 --name ollama ollama/ollama
