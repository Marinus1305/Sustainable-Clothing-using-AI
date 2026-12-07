# ♻️ Garment Upcycling Ideas

Upload a **front** and **back** photo of a garment lying flat, each with an **A4 sheet** in view.
The app segments the garment (RF-DETR, Fashionpedia classes), measures it, finds stains/holes,
builds a garment profile and ranks realistic upcycling ideas (kids beanie, kids shorts, crop top,
pillow cover, phone sleeve, coasters, arm warmers, tote, pouch …) that can really be cut from the
clean fabric, with 3D previews, cutting layouts on the photos and sewing guides.

Concept demo, not a verified physical feasibility system. Runs on free CPU hosting (Streamlit Community Cloud);
the SDXL photoreal step lives in the Kaggle notebook (needs a GPU).

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
The model `checkpoint_best_ema.pth` is not in the repo (GitHub's 100 MB limit). Put it next to
`streamlit_app.py`, or set `CHECKPOINT_URL` (e.g. a GitHub Release asset link) as an environment variable / secret.
