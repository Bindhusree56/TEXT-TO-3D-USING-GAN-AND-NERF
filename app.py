import os
import json
from flask import Flask, render_template, request, send_file
from inference.test_gan_inference import generate_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "generated_models")
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(BASE_DIR, "categories.json"), "r") as f:
    synset_to_name = json.load(f)

CATEGORY_NAMES = [name.strip().lower() for name in synset_to_name.values()]

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        raw_category = request.form.get("category")
        category = raw_category.strip().lower() if raw_category else ""

        if category not in CATEGORY_NAMES:
            return "Invalid category", 400

        try:
            output_path = generate_model(category)
        except Exception as exc:
            return f"Model generation failed: {exc}", 500

        if not os.path.exists(output_path):
            return "Model generation failed", 500

        return send_file(output_path, as_attachment=True)

    return render_template("index.html", categories=CATEGORY_NAMES)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)
