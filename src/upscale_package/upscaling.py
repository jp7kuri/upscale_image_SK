import os
from pathlib import Path
import cv2
import numpy as np
import torch
import requests
from tqdm import tqdm
from basicsr.archs.srvgg_arch import SRVGGNetCompact
from realesrgan import RealESRGANer

class TextImageProcessor:
    upsampler = None
    # 自動取得用URL
    MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"

    @staticmethod
    def _download_model(model_path):
        """モデルが存在しない場合に自動ダウンロードする"""
        if not os.path.exists(model_path):
            print(f"モデルが見つかりません。ダウンロード中: {model_path}")
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            response = requests.get(TextImageProcessor.MODEL_URL, stream=True)
            total_size = int(response.headers.get('content-length', 0))
            with open(model_path, 'wb') as f, tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            print("ダウンロード完了")

    @staticmethod
    def initialize_model(modelpath="./model/realesr-general-x4v3.pth"):
        try:
            model_path_obj = Path(modelpath).resolve()
            # 自動ダウンロード処理の呼び出し
            TextImageProcessor._download_model(model_path_obj)
            
            model = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type='prelu')
            
            # デバイス判定
            if torch.cuda.is_available(): device = torch.device("cuda")
            elif torch.backends.mps.is_available(): device = torch.device("mps")
            else: device = torch.device("cpu")
            
            TextImageProcessor.upsampler = RealESRGANer(
                scale=4, 
                model_path=str(model_path_obj), 
                model=model, 
                tile=800, 
                tile_pad=20, 
                pre_pad=20, 
                half=(device.type != 'cpu'), 
                device=device)
            return True
        except Exception as e:
            print(f"initialize_model().Error : {e}")
            return False

    @staticmethod
    def fit_to_16x9_canvas(img, twidth):
        try:
            target_height = int(twidth * 9 / 16)
            h, w = img.shape[:2]
            scale = min(twidth / w, target_height / h)
            new_w, new_h = int(w * scale), int(h * scale)
            resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((target_height, twidth, 3), dtype=np.uint8)
            x_offset = (twidth - new_w) // 2
            y_offset = (target_height - new_h) // 2
            canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_img
            return canvas
        except Exception as e:
            print(f"fit_to_16x9_canvas().Error : {e}")
            return None

    @staticmethod
    def process_image(fpath, twidth):
        try:
            fpath_path = Path(fpath).resolve()
            img = cv2.imread(str(fpath_path), cv2.IMREAD_UNCHANGED)
            if img is None: return False
            
            if TextImageProcessor.upsampler is None: return False

            if img.shape[1] < 1200:
                img, _ = TextImageProcessor.upsampler.enhance(img, outscale=4)
            
            canvas = TextImageProcessor.fit_to_16x9_canvas(img, twidth)
            if canvas is not None:
                cv2.imwrite(str(fpath_path), canvas)
                return True
            return False
        except Exception as e:
            print(f"process_image().Error : {e}")
            return False

    @staticmethod
    def process(listfile, twidth=1200, modelpath="./model/realesr-general-x4v3.pth"):
        if not isinstance(listfile, list): return False
        if TextImageProcessor.initialize_model(modelpath):
            for fpath in listfile:
                TextImageProcessor.process_image(fpath, twidth)
            return True
        return False