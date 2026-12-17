
import os
import json
# pyrefly: ignore[missing-import]
from flask import Flask, render_template, request, send_file
from inference.test_gan_inference import generate_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "generated_models")
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.join(BASE_DIR, "categories.json"), "r") as f:
    synset_to_name = json.load(f)

CATEGORY_NAMES = list(synset_to_name.values())

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        category = request.form.get("category")

        if category not in CATEGORY_NAMES:
            return "Invalid category", 400

        output_path = generate_model(category)

        if not os.path.exists(output_path):
            return "Model generation failed", 500

        return send_file(output_path, as_attachment=True)

    return render_template("index.html", categories=CATEGORY_NAMES)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)
