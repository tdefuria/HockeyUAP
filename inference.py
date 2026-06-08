import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

def load():
    model = YOLO('models/HockeyAI_model_weight.pt')

    model.info()
    return model

def infer(model, imgs_in):
    """
    Takes a list of file names and runs inference on those images.
    Save the result images with bounding boxes to <img_name>_result.jpg
    :return: nothing
    """
    model.eval()
    results = model(imgs_in)
    for item in zip(results, imgs_in):
        path_string = f"./img/result_{item[1].split('./img/')[1]}"
        print(path_string)
        item[0].save(filename=path_string)
        print('saved result'+item[1])

def all_confidences(model, filename):
    class_names = model.names
    results = model(filename)
    print(results[0].probs)
    with torch.no_grad():
        # 1. Initialize the LetterBox padder (default stride for YOLO is 32)
        # Ensure the size matches your model's expected input (e.g., 640)
        padder = LetterBox(new_shape=(640, 640), stride=32, auto=True)

        # 2. Resize and pad your original image
        img_padded = padder(image=results[0].orig_img)

        # 3. Transpose, add batch dimension, and normalize (exactly as before)
        img_numpy = img_padded.transpose(2, 0, 1)[None] / 255.0

        # 4. Convert to PyTorch Tensor and match device
        img_tensor = torch.from_numpy(img_numpy).float().to(next(model.parameters()).device)

        # 5. Run raw inference
        raw_output = model.model(img_tensor)
    predictions = raw_output[0].squeeze(0)
    print(len(predictions))
    print(len(raw_output[0]))

    # raw_boxes = predictions[:4, :]
    # raw_logits = predictions[7:, :] # does the num classes include one for background?
    # all_class_probs = torch.sigmoid(raw_logits)
    # for box in results[0].boxes:
    #
    #     box_xywhn = box.xywhn[0]
    #
    #     distances = torch.norm(raw_boxes.T - box.xywh[0].cpu(), dim=1)
    #     matched_anchor_idx = torch.argmin(distances)
    #
    #     box_probabilities = all_class_probs[:, matched_anchor_idx]
    #
    #     print(f"\n--- Bounding Box (Top Class: {class_names[int(box.cls[0].item())]}) ---")
    #     for class_id, prob in enumerate(box_probabilities):
    #         prob_val = prob.item()
    #
    #         if prob_val > 0.01:
    #             print(f"Class: {class_names[class_id]} | Confidence: {prob.detach().cpu().numpy():.4f}")



def main():
    """
    Helping to import/build model from .pt file:
    https://www.geeksforgeeks.org/deep-learning/understanding-file-extensions-in-pytorch-pt-pth-and-pwf/

    :return:
    """
    model = YOLO('models/HockeyAI_model_weight.pt')

    model.info()

    #model.eval() # necessary?
    all_confidences(model, "./io/zwift.jpg")
    """print(model.names)
    results = model("./io/zwift.jpg")
    for result in results:
        boxes = result.boxes
        masks = result.masks
        keypoints = result.keypoints
        probs = result.probs
        obb = result.obb
        result.show()
        print(f'boxes: {boxes.data}') # data is tensor([], size=(0, 6))
        # boxes.data.shape = torch.Size([0, 6]) for no obj det'd
        print(f'{boxes.conf} confidence of the boxes')
        print(f'{boxes.data.shape} is the shape for this file detections')
        print(f'masks: {masks}')
        print(f'keypoints: {keypoints}')
        print(f'probs: {probs}')
        print(f'obb: {obb}')
        result.save(filename='result_zwift.jpg')"""

if __name__ == '__main__':
    main()