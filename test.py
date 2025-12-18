import torch
import os
import shutil
from PIL import Image

def test(model, config, transform):
    device = torch.device(config.system.device if torch.cuda.is_available() else "cpu")
    
    model_path = os.path.join(config.path.save_dir, "model_final.pth")
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found")
        return
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    output_dir = os.path.join(config.path.test_dir, "filtered_photos")
    os.makedirs(output_dir, exist_ok=True)
    
    image_exts = ('.jpg', '.jpeg', '.png')
    test_images = [f for f in os.listdir(config.path.test_dir) if f.lower().endswith(image_exts)]
    
    print(f"Testing {len(test_images)} images")
    
    results = []
    with torch.no_grad():
        for img_name in test_images:
            img_path = os.path.join(config.path.test_dir, img_name)
            
            raw_img = Image.open(img_path).convert('RGB')
            input_tensor = transform(raw_img).unsqueeze(0).to(device)
        
            logits, score = model(input_tensor)
            
            probs = torch.softmax(logits, dim=1)
            is_photo_prob = probs[0][1].item() 
            struct_score = score.item()       
            
            if is_photo_prob > 0.8 and struct_score > 0.7:
                shutil.copy(img_path, os.path.join(output_dir, img_name))
                status = "Keep"
            else:
                status = "Discard"
                
            print(f"Image name: {img_name} | Photo Probability: {is_photo_prob:.2f} | Struct Score: {struct_score:.2f} | Result: {status}")