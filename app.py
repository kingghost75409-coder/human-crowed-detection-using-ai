# Human & Animal Detection System - Web Application (Flask Backend + React Frontend)



## 2. Import Necessary Libraries


from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import cv2
import numpy as np
import os
import smtplib
from datetime import datetime


## 3. Setup Flask Application

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
app.config['PROCESSED_FOLDER'] = 'processed/'
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

## 4. Load HAAR Cascade Models


human_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')
animal_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalcatface.xml')


## 5. Preprocessing Function


def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


## 6. Detection Function


def detect_objects(frame):
    gray = preprocess_frame(frame)
    humans = human_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    animals = animal_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    
    human_count, animal_count = len(humans), len(animals)
    
    for (x, y, w, h) in humans:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
    
    for (x, y, w, h) in animals:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)
    
    return frame, human_count, animal_count


## 7. Email Alert Function


def send_email_alert(human_count, animal_count):
    sender_email = "your_email@gmail.com"
    receiver_email = "alert_receiver@gmail.com"
    password = "your_password"
    subject = "Alert: High Object Detection!"
    body = f"Humans detected: {human_count}\nAnimals detected: {animal_count}"
    message = f"Subject: {subject}\n\n{body}"
    
    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(sender_email, password)
        server.sendmail(sender_email, receiver_email, message)
        print("Alert Email Sent!")


## 8. Video Processing Endpoint


@app.route('/upload', methods=['POST'])
def upload_video():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    processed_filepath = os.path.join(app.config['PROCESSED_FOLDER'], filename)
    file.save(filepath)
    
    cap = cv2.VideoCapture(filepath)
    log = []
    out = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame, human_count, animal_count = detect_objects(frame)
        if out is None:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(processed_filepath, fourcc, 20.0, (frame.shape[1], frame.shape[0]))
        
        out.write(frame)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log.append(f"{timestamp} - Humans: {human_count}, Animals: {animal_count}")
        
        if human_count > 5 or animal_count > 3:
            send_email_alert(human_count, animal_count)
    
    cap.release()
    if out:
        out.release()
    generate_report(log)
    return jsonify({"message": "Video processed successfully", "log": log, "processed_video": processed_filepath})

## 9. Report Generation


def generate_report(log):
    filename = "detection_report.txt"
    with open(filename, "w") as f:
        for entry in log:
            f.write(entry + "\n")
    print(f"Report saved as {filename}")


## 10. Endpoint to Serve Processed Video


@app.route('/processed_video/<filename>', methods=['GET'])
def get_processed_video(filename):
    return send_file(os.path.join(app.config['PROCESSED_FOLDER'], filename), as_attachment=True)


## 11. Run Flask Server


if __name__ == '__main__':
    app.run(debug=True)


