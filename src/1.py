import os
from pathlib import Path


SRC_DIR=Path(__file__).resolve().parent
project_root=SRC_DIR.parent
data_dir=project_root/"data"
models_dir=project_root/"models"
database=data_dir

data_dir.mkdir(parent=True,exist_ok=True)
models_dir.mkdor(parents=True,exist_ok=True)


