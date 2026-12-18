# Real-Time Face Detection and Recognition Prototype

**Designed and developed by Shibam**

A local Python prototype for face detection and similarity matching. It uses
OpenCV YuNet to detect faces, OpenCV SFace to produce 128-value face embeddings,
CLAHE to improve uneven lighting, and bilateral filtering to reduce image noise.
The Streamlit interface provides a browser webcam stream and an image upload
mode for testing and enrollment.
The local Streamlit toolbar is set to minimal so the Deploy controls are hidden.

## Requirements

- Python 3.10 or newer
- A webcam for live mode (optional)
- Internet access on the first launch to download the two OpenCV Zoo ONNX models

Install and run from this directory in PowerShell:

1. In VS Code, run **Python: Create Environment** from the Command Palette,
   choose **Venv**, and select Python 3.10 or newer. This creates `.venv` and
   selects it for the workspace.
2. In the integrated PowerShell terminal, run:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
   ```

Open the local URL printed by Streamlit. The first launch downloads YuNet and
SFace model files from the OpenCV Zoo GitHub repository into `models/`. Images
and dataset files are not downloaded automatically.

## Run from GitHub

Add this project folder to the GitHub repository, commit it, and push it to
the `main` branch. On Streamlit Community Cloud:

1. Open <https://share.streamlit.io/>.
2. Choose **Create app**.
3. Select the `shibam0005/BDP` repository.
4. Set **Main file path** to:

   ```text
   Desktop/Real-Time Face Detection and Recognition System for Access Control/app.py
   ```

5. Deploy the app.

When a teacher clones the repository instead, open the project folder and run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

The first launch downloads the ONNX models and the app starts with an empty
local gallery. No API key or secret is required.

## Use

1. In **Image / enrollment**, upload a clear, consented face image.
2. Select the face to enroll and give it an identity label. Multiple images can
   be enrolled for the same label to provide more reference samples.
3. Open **Manage profiles** to rename an identity or update its employee ID,
   department, role, and notes. Saving a profile keeps its enrolled face
   embeddings.
4. Use **Live webcam** or upload another image to test matching.
5. Adjust the cosine similarity threshold for experimentation. The default
   (`0.363`) is a starting point, not a production security setting.

LFW-style images can be uploaded one at a time for enrollment; use the same
identity label for images of the same person. The app stores profile details and
computed embeddings in `data/gallery.json`, not the uploaded image itself.
Existing galleries are upgraded to the new format when a profile is first
saved, while preserving their embeddings. Treat profile details and embeddings
as sensitive data: use consented data, restrict local machine access, and
delete `data/gallery.json` when no longer needed.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

## Limitations

This is a demonstration, not an access-control product. It has no liveness or
spoof detection, does not calibrate thresholds for a target population, and
does not unlock hardware or make production authorization decisions. Face
matching may produce false accepts/rejects and can perform unevenly across
lighting conditions and demographic groups. Do not use it as the sole means
of granting or denying access.
