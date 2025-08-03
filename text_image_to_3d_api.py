import os, time, shutil, glob, zipfile, threading, queue, sqlite3, json
from typing import Dict
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import torch
import uvicorn
from datetime import datetime
from stable_diffusion_21.sd21 import get_sd21_generator
import uuid
from fastapi.responses import FileResponse


from gradio_app_recon import preprocess, run_pipeline, process_3d, sam_init, load_wonder3d_pipeline, TestConfig
from utils.misc import load_config
from omegaconf import OmegaConf

# --------------------------
# Global Setup
# --------------------------
app = FastAPI()
os.makedirs("outputs", exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

DB_PATH = "jobs.db"
job_queue = queue.Queue()

# --------------------------
# Database Helpers
# --------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            title TEXT,
            status TEXT,
            input_file TEXT,
            folder TEXT,
            guidance_scale REAL,
            steps INT,
            seed INT,
            crop_size INT,
            results_json TEXT,
            created_at TEXT,
            updated_at TEXT
        )
        """)
        # Add column if DB already exists
        try:
            conn.execute("ALTER TABLE jobs ADD COLUMN title TEXT")
        except sqlite3.OperationalError:
            pass
        conn.commit()

def generate_job_id():
    return f"{int(time.time())}_{uuid.uuid4().hex[:6]}"

def add_job(job_id, status, input_file, folder, guidance_scale, steps, seed, crop_size, title=None):
    now = datetime.utcnow().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
        INSERT INTO jobs (job_id, title, status, input_file, folder, guidance_scale, steps, seed, crop_size, results_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (job_id, title, status, input_file, folder, guidance_scale, steps, seed, crop_size, "{}", now, now))
        conn.commit()


def update_job(job_id, status=None, results=None, error=None):
    now = datetime.utcnow().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        job = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if not job:
            return
        results_json = json.dumps(results or {})
        conn.execute("""
        UPDATE jobs SET status=?, results_json=?, updated_at=?
        WHERE job_id=?
        """, (status, results_json, now, job_id))
        conn.commit()

def get_job(job_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row:
            return dict(row)
        return None

def get_all_jobs():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]

# --------------------------
# Worker Function
# --------------------------
def worker():
    while True:
        job_id = job_queue.get()
        if job_id is None:
            break
        try:
            job = get_job(job_id)
            job_type = "wonder3d" if job["input_file"].lower().endswith((".png",".jpg",".jpeg")) else "imagegen"
            update_job(job_id, status="processing")

            if job_type == "wonder3d":
                results = process_job(job_id)
            else:
                results = process_image_job(job_id)

            update_job(job_id, status="completed", results=results)
        except Exception as e:
            update_job(job_id, status="failed", results={"error": str(e)})
        finally:
            job_queue.task_done()


# --------------------------
# Process a Job
# --------------------------
def process_job(job_id: str):
    job = get_job(job_id)
    folder = job["folder"]
    input_path = job["input_file"]

    # Lazy load Wonder3D + SAM
    print("Loading Wonder3D pipeline and SAM predictor...")
    cfg = load_config("./configs/mvdiffusion-joint-ortho-6views.yaml")
    cfg = OmegaConf.merge(OmegaConf.structured(TestConfig), cfg)
    pipeline = load_wonder3d_pipeline(cfg)
    pipeline.to("cuda:0")
    predictor = sam_init()

    img = Image.open(input_path).convert("RGBA")
    processed_highres, _ = preprocess(predictor, img)
    outputs = run_pipeline(
        pipeline, cfg, processed_highres,
        job["guidance_scale"], job["steps"], job["seed"], job["crop_size"],
        ["Write Results"]
    )

    latest_scene = max(glob.glob("outputs/cropsize-*"), key=os.path.getmtime)
    rgb_views = sorted(glob.glob(f"{latest_scene}/rgb_*.png"))
    normal_views = sorted(glob.glob(f"{latest_scene}/normals/normals_*.png"))
    masked_views = sorted(glob.glob(f"{latest_scene}/masked_colors/rgb_*.png"))

    obj_file = process_3d("train", "outputs", job["guidance_scale"], job["crop_size"])

    for path in rgb_views + normal_views + masked_views:
        shutil.copy(path, folder)
    if obj_file and os.path.exists(obj_file):
        shutil.copy(obj_file, folder)

    # Create ZIP
    zip_path = f"{folder}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, _, files in os.walk(folder):
            for file_name in files:
                file_path = os.path.join(root, file_name)
                arcname = os.path.relpath(file_path, start="outputs")
                zipf.write(file_path, arcname)

    # Cleanup VRAM
    del pipeline
    del predictor
    torch.cuda.empty_cache()
    print("Freed Wonder3D VRAM after job.")

    base_url = "/outputs"
    make_url = lambda path: base_url + "/" + os.path.relpath(path, start="outputs")

    return {
        "rgb_views": [make_url(v) for v in rgb_views],
        "normal_views": [make_url(v) for v in normal_views],
        "masked_views": [make_url(v) for v in masked_views],
        "obj_file": make_url(obj_file) if obj_file else None,
        "zip_file": make_url(zip_path),
        "session_folder": make_url(folder)
    }

# --------------------------
# Process Image Gen Job (queued)
# --------------------------
def process_image_job(job_id: str):
    job = get_job(job_id)
    prompt = job["title"] or "Untitled Prompt"

    # We store the prompt in input_file for simplicity
    with open(job["input_file"], "r") as f:
        prompt_text = f.read().strip()

    generator = get_sd21_generator()

    image, file_path = generator.generate_image(
        prompt=prompt_text,
        width=512,
        height=512,
        num_inference_steps=int(job["steps"]),
        guidance_scale=float(job["guidance_scale"]),
        seed=int(job["seed"]) if job["seed"] else None,
        save_image=True
    )

    # Move file into outputs
    outputs_dir = job["folder"]
    os.makedirs(outputs_dir, exist_ok=True)
    output_file = os.path.join(outputs_dir, os.path.basename(file_path))
    os.replace(file_path, output_file)

    zip_path = f"{outputs_dir}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(output_file, arcname=os.path.relpath(output_file, start="outputs"))

    # Clean GPU cache
    torch.cuda.empty_cache()

    return {
        "image_file": f"/outputs/{os.path.relpath(output_file, start='outputs')}",
        "zip_file": f"/outputs/{os.path.relpath(zip_path, start='outputs')}"
    }


# --------------------------
# FastAPI Endpoints
# --------------------------
@app.post("/upload")
async def upload_image(
    file: UploadFile = File(...),
    guidance_scale: float = Form(1.0),
    steps: int = Form(50),
    seed: int = Form(42),
    crop_size: int = Form(192),
    title: str = Form(None),
):
    job_id = generate_job_id()
    folder = os.path.join("outputs", f"job_{job_id}")
    os.makedirs(folder, exist_ok=True)
    input_path = os.path.join(folder, file.filename)

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Store title in DB
    add_job(job_id, "queued", input_path, folder, guidance_scale, steps, seed, crop_size, title)
    job_queue.put(job_id)

    return {"job_id": job_id, "status": "queued", "title": title}


@app.get("/status/{job_id}")
async def check_status(job_id: str):
    job = get_job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    job["results"] = json.loads(job["results_json"]) if job["results_json"] else {}
    return job

@app.get("/jobs")
async def list_jobs():
    jobs = get_all_jobs()
    for job in jobs:
        job["results"] = json.loads(job["results_json"]) if job["results_json"] else {}
    return jobs


@app.get("/download/{job_id}")
async def download_job(job_id: str):
    job = get_job(job_id)
    if not job:
        return JSONResponse({"error": "Job not found"}, status_code=404)

    # Convert to absolute path
    zip_path = os.path.abspath(f"{job['folder']}.zip")
    print("Serving file:", zip_path)  # Debug print

    if not os.path.exists(zip_path):
        return JSONResponse({"error": "Zip file not found"}, status_code=404)

    filename = f"{job['title'] or job_id}.zip"
    return FileResponse(path=zip_path, filename=filename, media_type="application/zip")

@app.post("/generate_image")
async def generate_image_job(
    prompt: str = Form(...),
    steps: int = Form(20),
    guidance_scale: float = Form(7.5),
    seed: int = Form(None),
    title: str = Form(None)
):
    job_id = generate_job_id()
    folder = os.path.join("outputs", f"job_{job_id}")
    os.makedirs(folder, exist_ok=True)

    # Save prompt to a file as job input
    input_path = os.path.join(folder, "prompt.txt")
    with open(input_path, "w") as f:
        f.write(prompt)

    # Queue job like Wonder3D
    add_job(job_id, "queued", input_path, folder, guidance_scale, steps, seed, 0, title)
    job_queue.put(job_id)

    return {"job_id": job_id, "status": "queued", "title": title, "prompt": prompt}


# --------------------------
# Startup
# --------------------------
init_db()

# Reload queued or processing jobs
with sqlite3.connect(DB_PATH) as conn:
    rows = conn.execute("SELECT job_id FROM jobs WHERE status IN ('queued','processing')").fetchall()
    for (jid,) in rows:
        job_queue.put(jid)

# Load pipeline

threading.Thread(target=worker, daemon=True).start()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
