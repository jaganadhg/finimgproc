#!/usr/bin/env python
from typing import Any

import numpy as np
from PIL import (Image, ImageDraw)
import cv2
import pandas as pd

def draw_bbox_image(image_data: np.array, bboxes : np.array) -> Any:
    """
        Draw bounding boxes in a given image
        :param image_data: Base image
        :param bboxes: Bounding box info
        :returns None:

    """
    if type(bboxes) == np.ndarray:
        bboxes = bboxes.tolist()
    src_img = Image.fromarray(image_data.astype(np.uint8),'RGB')
    draw = ImageDraw.Draw(src_img)
    draw.rectangle(bboxes[0:4],outline="blue")
    
    return src_img

def load_raw_images(img_dir: str) -> list:
    """
        Read raw images and store it as a list of numpy arrays.
        :param image_dir: path to images files
        :returns images_array: list containing images numpy file
    """
    images_array = list()
    image_files = glob.glob(img_dir+"/*.tif")

    for img_file in image_files:
        image_data = Image.open(img_file) #cv2.imread(img_file)
        image_array.append(image_data)
    
    return images_array

def resize_maspect(image_data : np.array, width: float = None,
                   height : float = None, inter: int = cv2.INTER_AREA) -> np.array:
    """
        Resize an image by maintaining the aspect ratio.
        Ref answer by :nathancy in SO - https://stackoverflow.com/questions/56857820/optimal-way-to-resize-an-image-with-opencv-python
        :param image_data: image data as nmpu array
        :param width: width of image 
        :param height: height of image
        :param inter: opencv interploation method
        :return resized_image: resized image

        >>> resize_ration = 0.6
        >>> width = int(image_data.shape[1] * resize_ration)

        >>> resisezed_imgs = resize_maspect(image_data,width=width)
    """
    resisezed_img = None
    diamensions = None
    (n_height, n_width) = image_data.shape[:2]

    #OpenCV takes widhth/height as int for resizing
    if width is not None and type(width) is not int:
        width = int(width)
    
    if height is not None and type(height) is not int:
        height = int(height)

    if width is None and height is None:
        return image_data
    
    #Resize if width is None
    if width is None:
        ratio = height / float(n_height)
        diamensions = (int(n_width * ratio), height)
    else:
        ratio = width / float(n_width)
        diamensions = (width, int(n_height * ratio))

    resisezed_img = cv2.resize(image_data,
                               diamensions,
                               interpolation=inter)

    return resisezed_img

def cut_paste_augument(canvas_img_pth : str, images_path : str,
                       bbox_frame : pd.DataFrame) -> np.ndarray:
    """ Paste the cheque components to ablank canvas and create new image
        :param canvas_img_pth: path to the canvas cheque image
        :param images_path: orogonal image path from where the elemets will be copied
        :param bbox_frame: Bounding box as a DataFrame
        :returns aug_cheque: Augumnted cheque image
    """
    elements = ['date','amount','ifsc','acno','sign','name']
    canvas = Image.open(canvas_img_pth)
    original_image = Image.open(images_path)

    aug_cheque = canvas.copy()

    for elem in elements:
        elem_bbox = list(bbox_frame[elem].to_list()[0])
        cropped_elem = original_image.crop(elem_bbox)
        aug_cheque.paste(cropped_elem,elem_bbox)
    
    return aug_cheque

def rescale_bbox(bbox_arr : np.ndarray, new_img_sp : np.ndarray) -> np.ndarray:
    """ Rescale the bounding boxes based on the image rescaling.
        :params bbox_arr: Original boundingbox
        :params new_img_sp: shape of new image
        :returns reshaped_bbox: Reshaped bounding box

        >>>> rescale_bbox(kords,resisezed_imgs.shape)
    """

    scale_x = new_img_sp[0]/new_img_sp[1]
    scale_y = new_img_sp[1]/new_img_sp[0]

    if type(bbox_arr) == np.ndarray:
        cords = list(bbox_arr)
        reshaped_bbox = [cords[0] * scale_x, cords[1] * scale_y,
        cords[2] * scale_x, cords[3] * scale_y]
    else:
        cords = bbox_arr
        reshaped_bbox = [cords[0] * scale_x, cords[1] * scale_y,
        cords[2] * scale_x, cords[3] * scale_y]
    
    return reshaped_bbox

if __name__ == "__main__":
    print()