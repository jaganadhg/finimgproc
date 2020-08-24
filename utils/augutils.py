import os
import sys
import glob
from typing import Any
from PIL import Image
import pandas as pd 
import numpy as np 
import random
import cv2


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
        try:
            #if bbox_frame[elem].to_list()[0] is not np.nan:
            elem_bbox = list(bbox_frame[elem].to_list()[0])
            cropped_elem = original_image.crop(elem_bbox)
            aug_cheque.paste(cropped_elem,elem_bbox)
        except:
            #print(elem,bbox_frame[elem].to_list()[0])
            pass
    
    return aug_cheque


def augument_data(data_info : pd.DataFrame, bbox_frame : pd.DataFrame, canvas_pth : str,
                  images_path : str,  aug_num: int = None) -> list:
    """ Augument the data for each bank type
        :param data_info: Cheque information about a bank. Obtained from the Excel data
        :param bbox_frame: Bounding boxes fort the data 
        :param canvas_path: Folder where the canvas is located
        :params images_path: path to original check images
        :params aug_per: Number of instance to be augumented
        :returns aug_data: Augumented data as list of list
    """

    #data_info.reset_index(inplace=True)

    checue_images = list()
    checue_bboxes = list()

    if aug_num is None:
        aug_num = data_info.shape[0]
    
    fins_name = data_info.BANK[0]

    for aug_num in range(aug_num):
        curr_index = random.randint(data_info.index.start, data_info.index.stop - 1)
        
        tmp_image_no = data_info['CHEQUE NO '][curr_index]
        
        if fins_name == "syndicate":
            chk_img_name = 'Cheque ' + "0" + str(tmp_image_no) + '.tif'
        else:
            chk_img_name = 'Cheque ' + str(tmp_image_no) + '.tif'
            
        bbox_curr = bbox_frame[bbox_frame.filename == chk_img_name]
        image_path = images_path + chk_img_name
        canvas_loc = canvas_pth + fins_name + "_mask.tiff"

        aug_check_image = cut_paste_augument(canvas_loc,image_path,bbox_curr)
        checue_images.append(aug_check_image)
        bbox_curr.filename = fins_name + "_aug_" + str(aug_num)
        checue_bboxes.append(bbox_curr)

    checue_bboxes = pd.concat(checue_bboxes)
    return (checue_images,checue_bboxes)

if __name__ == "__main__":
    aug_images = augument_data('axis_data',
                               'all_data.hdf5',
                               '/home/jaganadhg/AI_RND/IDRBT_Cheque_Image_Dataset/cutpastem/mask_bn/',
                               '/home/jaganadhg/AI_RND/IDRBT_Cheque_Image_Dataset/300/')