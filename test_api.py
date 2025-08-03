import requests
import time
import os

API_URL = "http://127.0.0.1:8000"

def poll_job(job_id):
    """Poll the job status until completion or failure."""
    while True:
        time.sleep(5)
        status = requests.get(f"{API_URL}/status/{job_id}").json()
        print(f"Job {job_id} status: {status['status']}")
        if status["status"] in ("completed", "failed"):
            return status

def download_result(job_status):
    """Download the job's result ZIP or image."""
    results = job_status.get("results", {})
    
    # Try ZIP first
    zip_file = results.get("zip_file")
    if zip_file:
        full_url = f"{API_URL}{zip_file}"
        local_zip = os.path.basename(zip_file)
        print(f"Downloading: {full_url}")
        res = requests.get(full_url, stream=True)
        with open(local_zip, "wb") as f:
            for chunk in res.iter_content(8192):
                f.write(chunk)
        print(f"Downloaded ZIP to {local_zip}")
        return

    # Otherwise, try image file
    image_file = results.get("image_file")
    if image_file:
        full_url = f"{API_URL}{image_file}"
        local_file = os.path.basename(image_file)
        print(f"Downloading: {full_url}")
        res = requests.get(full_url, stream=True)
        with open(local_file, "wb") as f:
            for chunk in res.iter_content(8192):
                f.write(chunk)
        print(f"Downloaded image to {local_file}")


if __name__ == "__main__":
    # ---------------------------
    # 1. Submit Wonder3D Job
    # ---------------------------
    wonder3d_image = "images/box.png"
    print("Submitting Wonder3D job...")
    with open(wonder3d_image, "rb") as f:
        res = requests.post(f"{API_URL}/upload",
                            files={"file": f},
                            data={"guidance_scale": 1.0, "steps": 20, "title": "Wonder3D Test"})
        job1 = res.json()
        print("Wonder3D Job:", job1)

    # ---------------------------
    # 2. Submit Stable Diffusion Job
    # ---------------------------
    prompt = "a futuristic cyberpunk street at night with neon lights, highly detailed"
    print("\nSubmitting Stable Diffusion 2.1 job...")
    res = requests.post(f"{API_URL}/generate_image",
                        data={
                            "prompt": prompt,
                            "steps": 20,
                            "guidance_scale": 7.5,
                            "title": "SD21 Test"
                        })
    job2 = res.json()
    print("SD21 Job:", job2)

    job_ids = [job1["job_id"], job2["job_id"]]

    # ---------------------------
    # 3. Poll queue for both jobs
    # ---------------------------
    for jid in job_ids:
        print(f"\nPolling job {jid}...")
        status = poll_job(jid)
        print("Final status:", status)
        download_result(status)

    print("\nAll jobs completed and results downloaded.")
