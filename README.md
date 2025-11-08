# train_object_detection
Train and deploy custom YOLO object detection models locally with dataset labeling, GPU support, and object count reporting.
AiTrain — Local YOLO Training & Inference
=====================================

Author: Kyaw Zaya Thu (aka "Zayn_ShadowSong")
Signature:
   __   __           _               _          
   \ \ / /__ _  _ __| |__  _ __  ___| |__  ___  
    \ V / _ \ || / _` / _ \| '_ \/ _ \ '_ \/ -_) 
     \_/\___/\_,_\__,_\___/| .__/\___/_.__/\___| 
                          |_| 
       — Zayn_ShadowSong  

Version: 1.0 • Published: 2025-11-08 07:31

System Requirements
-------------------
- Windows 10/11 64-bit (macOS/Linux ok with path tweaks)
- NVIDIA GPU (recommended) with recent drivers; CUDA 12.1 support
- RAM: 8 GB min (16+ GB recommended)
- Disk: 10+ GB free
- Display: 1080p recommended

Software Requirements
---------------------
- Python 3.12.x
- VS Code (recommended) + Python extension
- Pip packages in venv:
  torch torchvision torchaudio (cu121), ultralytics, opencv-python, matplotlib, pyyaml
- Optional: Git
- Optional for dataset QA: Label Studio — https://labelstud.io/guide/quick_start

Label Studio → data.zip → Extract
---------------------------------
1) Clean/label your dataset in Label Studio.
2) Export as data.zip.
3) Extract data.zip into YOLOProject so you get:
   <YOUR_PATH>\YOLOProject\custom_data\images\*.jpg
                                  \labels\*.txt
                                  \classes.txt

Quick Start
-----------
    cd <YOUR_PATH>\YOLOProject
    py -3.12 -m venv yolo-venv
    .\yolo-venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    pip install ultralytics opencv-python matplotlib pyyaml
    python -c "import torch;print(torch.__version__, torch.cuda.is_available())"

Then open the notebook:
    YOLOProject\Train_YOLO_Local_Final.ipynb

Credits
-------
Author: Kyaw Zaya Thu (Zayn_ShadowSong)
