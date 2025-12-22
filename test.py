import torch
import os
import shutil
from PIL import Image
from pathlib import Path
import json
from tqdm import tqdm

def test(model_wrapper, config):    
    test_image_dirs = list(Path(config['path']['test_dir']).glob('*'))
    
    print(f"Testing {len(test_image_dirs)} images")

    accuracy = 0.0
    total_images = 0
    succ_images = 0
    pred_photo_count = 0
    pred_photo_correct_count = 0
    
    results = []
    with torch.no_grad():
        for image_path in tqdm(test_image_dirs[:500]):
            img_path = os.path.join(image_path, 'image.jpg')
            
            raw_img = Image.open(img_path).convert('RGB')
            is_photo_prob, struct_score = model_wrapper.inference(raw_img)
                  
            with open(img_path.replace('image.jpg', 'analysis.json'), 'r') as f:
                analysis_gt = json.load(f)
            
            if analysis_gt['image_type'] == 'real_photo':
                gt_is_photo = 1
            else:
                gt_is_photo = 0
            
            if is_photo_prob >= 0.5:
                pred_is_photo = 1
            else:
                pred_is_photo = 0
            
            result = {
                'image_path': str(image_path),
                'gt_is_photo': gt_is_photo,
                'pred_is_photo': pred_is_photo,
                'is_photo_prob': is_photo_prob,
                'struct_score': struct_score
            }
            results.append(result)
    
    for res in results:
        total_images += 1
        if res['gt_is_photo'] == res['pred_is_photo']:
            succ_images += 1
        
        if res['pred_is_photo'] == 1:
            pred_photo_count += 1
            if res['gt_is_photo'] == 1:
                pred_photo_correct_count += 1
    accuracy = succ_images / total_images if total_images > 0 else 0
    photo_precision = pred_photo_correct_count / pred_photo_count if pred_photo_count > 0 else 0
    print(f"Total Images: {total_images}, Successful Predictions: {succ_images}, Accuracy: {accuracy:.4f}")
    print(f"Predicted Photos: {pred_photo_count}, Correct Photo Predictions: {pred_photo_correct_count}, Photo Precision: {photo_precision:.4f}")

from model import Model_hf
from transformers import AutoImageProcessor
class Model_hf_Infer():
    def __init__(self, ckpt_path='./checkpoints/model_epoch_1.pth'):
        self.model = Model_hf()
        self.model.load_state_dict(torch.load(ckpt_path, map_location='cuda'))
        self.model.eval()
        self.proc_dino = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        self.proc_siglip = AutoImageProcessor.from_pretrained("google/siglip-base-patch16-224")
    
    def inference(self, image_pil):
        image_pil_224 = image_pil.resize((224, 224))

        pv_dino = self.proc_dino(images=image_pil_224, return_tensors="pt")["pixel_values"].squeeze(0)
        pv_siglip = self.proc_siglip(images=image_pil_224, return_tensors="pt")["pixel_values"].squeeze(0)
        logits, score = self.model(pv_dino.unsqueeze(0), pv_siglip.unsqueeze(0))
        probs = torch.softmax(logits, dim=1)
        is_photo_prob = probs[0][1].item() 
        struct_score = score.item()       
        return is_photo_prob, struct_score


if __name__ == "__main__":
    config = {
        'system': {
            'device': 'cuda'
        },
        'path': {
            'save_dir': './checkpoints',
            'test_dir': '/home/v-huizliang/cv_project/rank_0'
        }
    }
    
    model_infer = Model_hf_Infer(ckpt_path=os.path.join(config['path']['save_dir'], "model_epoch_1.pth"))
    test(model_infer, config)
