import shutil
import gcsfs
from huggingface_hub import HfFileSystem, get_token

token = get_token()
print("Token found:", bool(token))  # Should print True

hf_fs = HfFileSystem(token=token, skip_instance_cache=True)
gcs_fs = gcsfs.GCSFileSystem()

hf_path = "facebook/sam3.1/sam3.1_multiplex.pt"
gcs_path = "cv-project-storage/sam3.1/sam3.1_multiplex.pt"

with hf_fs.open(hf_path, "rb") as src, gcs_fs.open(gcs_path, "wb") as dst:
    shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)  # 16MB chunks

print(f"Successfully streamed to gs://{gcs_path}")
