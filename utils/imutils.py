#!/usr/bin/env python

import numpy as np
from PIL import Image
import cv2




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