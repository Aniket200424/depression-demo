"""Gateway: receives video, orchestrates feature extraction + inference + report."""
import os, asyncio, time
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import httpx

app = FastAPI(title="Depression Screening Gateway")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Service URLs
OPENSMILE_URL  = os.getenv("OPENSMILE_URL",  "http://audio-opensmile:8001")
VGGISH_URL     = os.getenv("VGGISH_URL",     "http://audio-vggish:8003")
OPENFACE_URL   = os.getenv("OPENFACE_URL",   "http://visual-openface:8004")
DVLOG_TCN_URL  = os.getenv("DVLOG_TCN_URL",  "http://dvlog-tcn:8010")
MDD_ADFNET_URL = os.getenv("MDD_ADFNET_URL", "http://mdd-adfnet:8011")
REPORT_URL     = os.getenv("REPORT_URL",     "http://report-agent:8020")

TIMEOUT = httpx.Timeout(600.0)


async def extract_features(client, url, video_bytes, endpoint="/extract"):
    try:
        resp = await client.post(
            f"{url}{endpoint}",
            files={"video": ("input.mp4", video_bytes, "video/mp4")},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}


async def run_inference(client, url, features_payload, endpoint="/predict"):
    try:
        resp = await client.post(f"{url}{endpoint}", json=features_payload, timeout=TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}


async def generate_report(client, dvlog_result, mdd_result, report_type="summary"):
    try:
        resp = await client.post(
            f"{REPORT_URL}/report",
            json={"dvlog_result": dvlog_result, "mdd_result": mdd_result,
                  "report_type": report_type},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e), "report": "Report generation failed."}


@app.post("/analyze")
async def analyze_video(
    video: UploadFile = File(...),
    report_type: str = "summary",
):
    t0 = time.time()
    video_bytes = await video.read()

    async with httpx.AsyncClient() as client:
        # ── Step 1: Feature extraction ──
        # OpenFace runs ONCE and returns both landmark (136) and au_pose_gaze (45)
        opensmile_result, vggish_result, openface_result = await asyncio.gather(
            extract_features(client, OPENSMILE_URL, video_bytes),   # (T, 25)
            extract_features(client, VGGISH_URL,    video_bytes),   # (T, 128)
            extract_features(client, OPENFACE_URL,  video_bytes),   # landmarks + au_pose_gaze
        )

        # Check errors
        errors = {}
        for name, result in [("opensmile", opensmile_result),
                              ("vggish",    vggish_result),
                              ("openface",  openface_result)]:
            if "error" in result:
                errors[name] = result["error"]

        # ── Step 2: Route features to correct models ──
        # D-Vlog TCN: OpenSMILE (25) + OpenFace landmarks (136)
        dvlog_ok = "opensmile" not in errors and "openface" not in errors
        # MDD ADFNet: VGGish (128) + OpenFace AU+pose+gaze (45)
        mdd_ok   = "vggish" not in errors and "openface" not in errors

        dvlog_result = None
        mdd_result   = None

        inference_coros = []
        if dvlog_ok:
            inference_coros.append(("dvlog", run_inference(
                client, DVLOG_TCN_URL, {
                    "acoustic": opensmile_result.get("features", []),
                    "visual":   openface_result.get("landmarks", []),   # 136-dim
                }
            )))
        else:
            dvlog_result = {"error": f"Feature extraction failed: {errors}"}

        if mdd_ok:
            inference_coros.append(("mdd", run_inference(
                client, MDD_ADFNET_URL, {
                    "acoustic": vggish_result.get("features", []),
                    "visual":   openface_result.get("au_pose_gaze", []),  # 45-dim
                }
            )))
        else:
            mdd_result = {"error": f"Feature extraction failed: {errors}"}

        # Run inference in parallel
        if inference_coros:
            results = await asyncio.gather(*[coro for _, coro in inference_coros])
            for (name, _), result in zip(inference_coros, results):
                if name == "dvlog": dvlog_result = result
                else:               mdd_result   = result

        # ── Step 3: Model agreement ──
        dvlog_dep = dvlog_result.get("depression") if dvlog_result and "error" not in dvlog_result else None
        mdd_dep   = mdd_result.get("depression")   if mdd_result   and "error" not in mdd_result   else None

        models_agree = None
        if dvlog_dep is not None and mdd_dep is not None:
            models_agree = dvlog_dep == mdd_dep
            if not models_agree and report_type == "summary":
                report_type = "disagreement"

        # ── Step 4: Report ──
        report = await generate_report(client, dvlog_result, mdd_result, report_type)

    elapsed = time.time() - t0
    return {
        "status":       "ok",
        "elapsed_sec":  round(elapsed, 2),
        "dvlog_result": dvlog_result,
        "mdd_result":   mdd_result,
        "models_agree": models_agree,
        "report":       report,
        "errors":       errors if errors else None,
        "disclaimer":   "This is a research screening tool only. It is NOT a diagnostic tool. "
                        "Depression diagnosis requires clinical assessment by a licensed "
                        "mental health professional.",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
