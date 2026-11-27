FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ARG COMFYUI_VERSION=v0.42.1

# Weights are read from Runpod's cached-model mount (/runpod-volume/huggingface-cache/hub),
# a network volume (/runpod-volume/wan-models), or downloaded via hf_xet when WAN_ALLOW_DOWNLOAD=1.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    COMFY_DIR=/opt/ComfyUI \
    PORT=8080

# gcc + python3-dev are required by PyTorch's Triton JIT launcher for SageAttention on -runtime images.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates gcc g++ python3-dev libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch ${COMFYUI_VERSION} https://github.com/Comfy-Org/ComfyUI.git ${COMFY_DIR} \
 && python3 -m pip freeze | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/torch-constraints.txt \
 && python3 -m pip install -c /tmp/torch-constraints.txt -r ${COMFY_DIR}/requirements.txt \
      "huggingface_hub[hf_xet]>=0.34" "runpod>=1.7" "sageattention==1.0.6" \
 && python3 -c "import torch, sageattention; from sageattention import sageattn; assert torch.version.cuda and torch.version.cuda.startswith('12.8'), torch.version.cuda; print('torch', torch.__version__, 'sageattention', getattr(sageattention, '__version__', '1.0.6'), 'ok')"

COPY worker /app/worker
COPY handler.py /app/handler.py

EXPOSE 8080
CMD ["python3", "/app/worker/start.py"]
