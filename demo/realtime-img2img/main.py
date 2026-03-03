import markdown2

import logging
import uuid
import time
from types import SimpleNamespace
import asyncio
import os
import time
import mimetypes
import torch
from flask import Flask, request, redirect, url_for, render_template, Response, stream_with_context

from config import config, Args
from util import pil_to_frame, bytes_to_pil
from connection_manager import ConnectionManager, ServerFullException
from img2img import Pipeline
import cv2
import torch
from PIL import Image
import numpy as np
from img2img import Pipeline
from torchvision import transforms
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = '/user/uploads/'  # 업로드된 파일을 저장할 폴더
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def sort_key_func(file_name):
    # 파일 이름에서 숫자를 추출하여 정수로 변환
    # 예시 파일 이름: 'frame_10.png'
    parts = file_name.split('_')  # ['frame', '10.png']
    number_part = parts[1].split('.')[0]  # '10'
    return int(number_part)


class VideoProcessor:
    def __init__(self, config, pipeline):
        self.pipeline = pipeline
        self.config = config
        

    def process_video(self, video_path):
        """Process a video file frame by frame."""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("Can't open the WebCam")
            exit()

        transform = transforms.Compose([
            transforms.ToTensor(),  # Converts to [0, 1] range
        ])

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image)
            tensor_image = transform(pil_image)
            normalized_tensor = (tensor_image + 1) / 2 
            params = self.pipeline.InputParams()
            params = SimpleNamespace(**params.dict())
            params.image = normalized_tensor

            # Process the image frame
            processed_image = self.pipeline.predict(params) # Assuming predict returns a PIL Image
            
            w,h = processed_image.size
            resized_frame = cv2.resize(frame, (w, h))

            combined_image = cv2.hconcat([resized_frame, np.array(processed_image)])
            _, buffer = cv2.imencode('.jpg', np.array(combined_image))
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

        cap.release()

@app.route('/', methods=['GET'])
def index():

    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    file = request.files['file']
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        return redirect(url_for('process_video', filename=filename))
    return redirect(url_for('index'))

@app.route('/video/<filename>')
def process_video(filename):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16
    pipeline = Pipeline(config, device, torch_dtype)
    video_processor = VideoProcessor(config, pipeline)
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    return Response(video_processor.process_video(video_path),
                    mimetype='multipart/x-mixed-replace; boundary=frame')
                    

@app.route('/stream_webcam')
def stream_webcam():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16
    pipeline = Pipeline(config, device, torch_dtype)
    video_processor = VideoProcessor(config, pipeline)
    # video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    return Response(video_processor.process_video(0),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, threaded=True, host='0.0.0.0', port=8000)
