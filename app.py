"""
AI Automated Traffic Analysis System - Flask Backend
Enhanced: 4-Intersection Traffic Optimizer with Green Light Duration Control
"""

import os
import uuid
from flask import Flask, render_template, request, jsonify, send_from_directory
from detect import run_detection, load_model

app = Flask(__name__)

UPLOAD_DIR = os.path.join("static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {
    'png', 'jpg', 'jpeg', 'bmp', 'webp', 'tiff', 'tif',
    'gif', 'avif', 'heic', 'heif', 'svg', 'ppm', 'pgm', 'pbm'
}
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detector')
def detector():
    return render_template('detector.html')


@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Use JPG, PNG, BMP, WEBP, or TIFF."}), 400

    job_id = uuid.uuid4().hex[:10]
    job_dir = os.path.join(UPLOAD_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    ext = file.filename.rsplit('.', 1)[1].lower()
    input_filename = "input.{}".format(ext)
    input_path = os.path.join(job_dir, input_filename)
    file.save(input_path)

    try:
        results = run_detection(input_path, job_dir)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": "Detection failed: {}".format(str(e))}), 500

    if "error" in results:
        return jsonify(results), 500

    results["input_image_url"] = "/static/uploads/{}/{}".format(job_id, input_filename)
    results["output_image_url"] = "/static/uploads/{}/{}".format(job_id, results["output_image"])
    results["log_file_url"] = "/static/uploads/{}/{}".format(job_id, results["log_file"])

    veh_crop_urls = []
    for fname in results.get("extracted_vehicles", []):
        veh_crop_urls.append({
            "filename": str(fname),
            "url": "/static/uploads/{}/{}/{}".format(job_id, results["vehicle_crops_dir"], fname)
        })
    results["vehicle_crop_urls"] = veh_crop_urls

    all_crop_urls = []
    for fname in results.get("extracted_all", []):
        all_crop_urls.append({
            "filename": str(fname),
            "url": "/static/uploads/{}/{}/{}".format(job_id, results["all_crops_dir"], fname)
        })
    results["all_crop_urls"] = all_crop_urls

    return jsonify(results)


@app.route('/optimize', methods=['POST'])
def optimize():
    """
    4-Intersection Traffic Optimizer endpoint.
    Accepts images for North, East, South, West intersections.
    Returns vehicle counts, traffic density, and optimized green light durations.
    """
    directions = ['north', 'east', 'south', 'west']
    results_per_dir = {}
    errors = []

    job_id = uuid.uuid4().hex[:10]
    job_dir = os.path.join(UPLOAD_DIR, "optimize_{}".format(job_id))
    os.makedirs(job_dir, exist_ok=True)

    uploaded_any = False
    for direction in directions:
        if direction not in request.files:
            continue
        file = request.files[direction]
        if file.filename == '':
            continue
        if not allowed_file(file.filename):
            errors.append("{}: invalid file type".format(direction))
            continue

        uploaded_any = True
        ext = file.filename.rsplit('.', 1)[1].lower()
        input_filename = "{}_{}.{}".format(direction, job_id, ext)
        input_path = os.path.join(job_dir, input_filename)
        file.save(input_path)

        try:
            result = run_detection(input_path, job_dir)
            if "error" not in result:
                result["input_image_url"] = "/static/uploads/optimize_{}/{}" .format(job_id, input_filename)
                result["output_image_url"] = "/static/uploads/optimize_{}/{}".format(job_id, result["output_image"])
                results_per_dir[direction] = result
        except Exception as e:
            import traceback
            traceback.print_exc()
            errors.append("{}: detection failed - {}".format(direction, str(e)))

    if not uploaded_any:
        return jsonify({"error": "No images uploaded. Please upload at least one intersection image."}), 400

    # Calculate optimized green light durations
    # Proportional allocation based on vehicle count
    MIN_GREEN = 10   # seconds
    MAX_GREEN = 90   # seconds
    TOTAL_CYCLE = 120  # seconds per full cycle

    vehicle_counts = {}
    for direction in directions:
        if direction in results_per_dir:
            vehicle_counts[direction] = results_per_dir[direction]["summary"]["total_vehicles"]
        else:
            vehicle_counts[direction] = 0

    total_vehicles = sum(vehicle_counts.values())

    green_durations = {}
    if total_vehicles == 0:
        # Equal distribution if no vehicles detected
        for direction in directions:
            if direction in results_per_dir:
                green_durations[direction] = TOTAL_CYCLE // max(1, len(results_per_dir))
    else:
        # Proportional allocation with min/max clamping
        raw = {}
        for direction in directions:
            if direction in results_per_dir:
                proportion = vehicle_counts[direction] / total_vehicles
                raw[direction] = MIN_GREEN + proportion * (MAX_GREEN - MIN_GREEN)

        # Normalize to fit total cycle
        raw_total = sum(raw.values())
        for direction in raw:
            green_durations[direction] = round((raw[direction] / raw_total) * TOTAL_CYCLE) if raw_total > 0 else MIN_GREEN

    # Build final response
    intersections = {}
    for direction in directions:
        if direction in results_per_dir:
            r = results_per_dir[direction]
            intersections[direction] = {
                "vehicle_count": vehicle_counts.get(direction, 0),
                "traffic_density": r["summary"]["traffic_density"],
                "vehicle_breakdown": r.get("vehicle_breakdown", []),
                "green_duration": green_durations.get(direction, MIN_GREEN),
                "input_image_url": r.get("input_image_url", ""),
                "output_image_url": r.get("output_image_url", ""),
                "confidence_stats": r.get("confidence_stats", {}),
                "performance": r.get("performance", {})
            }

    return jsonify({
        "success": True,
        "job_id": job_id,
        "total_vehicles_detected": total_vehicles,
        "cycle_duration": TOTAL_CYCLE,
        "intersections": intersections,
        "errors": errors
    })


@app.route('/static/uploads/<path:filepath>')
def serve_upload(filepath):
    return send_from_directory(UPLOAD_DIR, filepath)


if __name__ == '__main__':
    print("")
    print("=" * 55)
    print("  AI Traffic Analysis System")
    print("  Loading detection model at startup...")
    print("=" * 55)
    load_model()
    print("")
    print("  Model ready! Starting server...")
    print("  Open: http://127.0.0.1:5000")
    print("=" * 55)
    print("")
    app.run(debug=False, host='0.0.0.0', port=5000)
