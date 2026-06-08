import time
import cv2
import inference

def main():
    """
    Breaking video into frames:
    https://elbruno.com/2022/01/08/python-%F0%9F%90%8D-export-video-frames-as-images-from-a-video-file-%F0%9F%8E%A5/

    :return:
    """
    video_capture = cv2.VideoCapture("io/test_recording_1.mp4")
    time.sleep(1.0)

    i = 0
    imgs_in = []
    while True:
        ret, frame = video_capture.read()

        if ret:
            i = i + 1
            imgNumber = str(i).zfill(5)
            name = './img/frame_' + str(imgNumber) + '.jpg'
            print ('Creating...' + name)

            # writing the extracted images
            cv2.imwrite(name, frame)
            imgs_in.append(name)
        else:
            break

    video_capture.release()
    cv2.destroyAllWindows()

    model = inference.load()
    inference.infer(model, imgs_in)

if __name__ == '__main__':
    main()