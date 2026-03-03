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
from tqdm import tqdm
import time

class VideoProcessor:
    def __init__(self, config, pipeline):
        self.pipeline = pipeline
        self.config = config
        

    def process_video(self, vid_list):
        """Process a video file frame by frame."""

        total_latency = 0
        avg_spf = 0

        avg_first = 0
        avg_second = 0

        for i in vid_list: 
            latency_start = time.time()
            video_path = os.path.join('/nfs_shared/sign_language/for_metric/raw', i)
            output_path_vid = os.path.join('/nfs_shared/sign_language/for_metric/streamdiffusion/video')
            output_path_frames_base  = os.path.join('/nfs_shared/sign_language/for_metric/streamdiffusion/frames', str(i))
            if not os.path.isdir(output_path_frames_base ):
                os.makedirs(output_path_frames_base )


            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            cap = cv2.VideoCapture()
            cap.open(video_path)
            videoWriter = cv2.VideoWriter(os.path.join(output_path_vid, os.path.basename(video_path)), fourcc, cap.get(cv2.CAP_PROP_FPS), (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
            all_f = cap.get(cv2.CAP_PROP_FRAME_COUNT)

            transform = transforms.Compose([
                transforms.ToTensor(),  # Converts to [0, 1] range
            ])

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


            num = 0
            fps_count = 0

            total_first =0
            total_second =0

            for i in tqdm(range(int(all_f))):
                
                ret, frame = cap.read()
                # Convert BGR to RGB
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image)

                start = time.time()

                tensor_image = transform(pil_image)
                normalized_tensor = (tensor_image + 1) / 2 
                params = self.pipeline.InputParams()
                params = SimpleNamespace(**params.dict())
                params.image = normalized_tensor

                # Process the image frame
                processed_image, first_time, second_time = self.pipeline.predict(params) # Assuming predict returns a PIL Image

                total_first+=first_time
                total_second+= second_time

                spf = time.time() - start
                fps_count+=spf

                resized_image = processed_image.resize((width, height))

                output_path_frames = os.path.join(output_path_frames_base,  f"{num}.jpg")
                resized_image.save(output_path_frames, "JPEG")
                num+=1

                opencv_image = np.array(resized_image)
                opencv_image = cv2.cvtColor(opencv_image, cv2.COLOR_RGB2BGR)

                videoWriter.write(opencv_image)
            print("for this vid, it takes for processing 1 frame:", fps_count/(num+1))

            print("for this vid, first step processsing time per 1 frame:", total_first/(num+1))
            print("for this vid, second step processsing time per 1 frame:", total_second/(num+1))

            avg_spf+= fps_count/(num+1)
            
            avg_first+= total_first /(num+1)
            avg_second+= total_second / (num+1)

            cap.release()
            videoWriter.release()
            cv2.destroyAllWindows()
        
            latency_for_one_vid = time.time() - latency_start
            print("for processing this vid, it takes:", latency_for_one_vid)
            total_latency +=latency_for_one_vid

        print("total_latency:", total_latency)
        print("average_latency:", total_latency/100)

        print("average secondperframe:", avg_spf/100)
        print("average first step processing time:", avg_first/100)
        print("average second step processing time:", avg_second/100)


# Setup the pipeline and device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch_dtype = torch.float16
pipeline = Pipeline(config, device, torch_dtype)

if __name__ == "__main__":
    video_processor = VideoProcessor(config, pipeline)
    vid_list =  os.listdir('/nfs_shared/sign_language/for_metric/raw')
    video_processor.process_video(vid_list)
