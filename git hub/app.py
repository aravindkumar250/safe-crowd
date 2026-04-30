from flask import Flask, render_template, request
import os
from model import predict_image

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        # Get threshold from user input (default to 100 if empty)
        user_limit = request.form.get("threshold", 100)
        try:
            limit = int(user_limit)
        except:
            limit = 100

        if file:
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)
            count, output = predict_image(path)

            # --- Safety Logic Layer ---
            if count < (limit * 0.7):
                status = "SAFE"
                color = "green"
            elif count < limit:
                status = "WARNING"
                color = "orange"
            else:
                status = "DANGER"
                color = "red"
            # --------------------------

            return render_template(
                "index.html",
                count=round(count),
                output_img=output,
                status=status,
                status_color=color,
                limit=limit
            )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)