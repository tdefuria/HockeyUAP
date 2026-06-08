import numpy as np
import cv2
from ultralytics import YOLO
import os

def objective_function(I_i, v, v_i_prime):
    """
    F(I_i, v, v_iprime)
    :param x:
    :param y:
    :return:
    """

    return

def guap(D, n_epoch):
    """
    Input is the Detector, Image set,
    max allowable perturbation pixel value,
    max allowable number of iterations
    :return: the universal perturbation v
    """
    D.eval()
    # 1.0 Initialize
    v = cv2.imread('io/gausnoise.jpg') # np.random.normal(127.5, 40, [1080, 1920, 3])
    # 1.5 Initialize v_i prime to zero (or also random)
    v_p = v.copy()

    # 2:
    for epoch in range(n_epoch):
        # Source - https://stackoverflow.com/a/2632251
        # Posted by Daniel Stutzbach, modified by community. See post 'Timeline' for change history
        # Retrieved 2026-06-05, License - CC BY-SA 3.0
        # 3:
        # print(len([name for name in os.listdir('./SHL/frames/') if os.path.isfile(os.path.join('./SHL/frames/', name))]))
        v_i = np.zeros((len([name for name in os.listdir('./SHL/frames/') if os.path.isfile(os.path.join('./SHL/frames/', name))]), 1))

        counter = 0
        print(f'in epoch: {epoch} starting to navigate dir')
        for name in os.listdir('./SHL/frames/'):
            if counter >= 4:
                break
            counter = counter + 1
            print(counter)
            if os.path.isfile(os.path.join('./SHL/frames/', name)):
                # 4: Run current image plus current UAP through detector
                results = D(['./SHL/frames/'+name]) # NEED TO ADD v, also!!!
                for result in results:

                    # 5: NEED TO ADD v + v_i, also!!!
                    if result.boxes.data.numel() != 0: # not null set of bounding boxes! or call.boxes.shape == (0, 6)
                        print(f'There are {result.boxes.data.numel()} boxes detected in : {name}!')
                    else: print("No objects detected in: " + name)
                    # 6: argmax
                    # max the objective function and penalize high noise pixel values or objects detected.
                    np.argmax( v_i)
                    # 7: clip
                    v = np.clip(v, 0, 255)
    return v

def main():
    #vt = cv2.imread('./SHL/frames/0a9c0d56-f575-4381-aa20-1deab36890f3.jpg')
    #print(vt)
    #print(vt.shape)
    model = YOLO('models/HockeyAI_model_weight.pt')
    guap(model, 1)



if __name__ == '__main__':
    main()