from fastapi import FastAPI, WebSocket, HTTPException, WebSocketDisconnect
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import Request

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
        

    def process_video(self, video_path, frames_path, output_path=None):
        """Process a video file frame by frame."""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened():
            print("Error opening video file")
            return

        if output_path:
            # Define the codec and create VideoWriter object
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, 20.0, (int(cap.get(3)), int(cap.get(4))))

        transform = transforms.Compose([
            transforms.ToTensor(),  # Converts to [0, 1] range
        ])

        i=0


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

            # Convert PIL Image back to BGR for OpenCV
            # opencv_image = np.array(processed_image)
            # opencv_image = cv2.cvtColor(opencv_image, cv2.COLOR_RGB2BGR)

            # if output_path:
            #     out.write(opencv_image)
            # else:
            #     cv2.imshow('Processed Frame', opencv_image)
            #     if cv2.waitKey(25) & 0xFF == ord('q'):
            #         break

            processed_image.save(frames_path+"/frame_"+str(i)+".png", "PNG")
            i+=1

        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()

        frames = [img for img in os.listdir(frames_path) if img.endswith('png')]
        frames.sort(key=sort_key_func)
        frame = cv2.imread(os.path.join(frames_path, frames[0]))
        height, width, layers = frame.shape

        # 비디오 라이터 초기화
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4용
        video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        for frame in frames:
            video.write(cv2.imread(os.path.join(frames_path, frame)))

        video.release()


# Setup the pipeline and device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch_dtype = torch.float16
pipeline = Pipeline(config, device, torch_dtype)

if __name__ == "__main__":
    video_processor = VideoProcessor(config, pipeline)
    video_path = "/user/NIA_SL_WORD1513_REAL01_F_square_crop.mp4"
    output_path = "/user/result_negavtive_square.mp4"
    frames_path = "/user/result_frames_negative"
    video_processor.process_video(video_path, frames_path, output_path if output_path.strip() != '' else None)
