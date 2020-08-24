#!/usr/bin/env python

import numpy as np
import pandas as pd



def create_ys(data : pd.DataFrame, norm_factor : np.float = None) -> np.array:
    """
        Convert the pandas dataframe to Y for training the model
        :param data: A pandas DataFrame contabing the bounding boxes
        :param norm_factor: Image normalisation factor to resize the
                            bounding boxes.
        :returns ys: the numpy arry
    """
    
    categories = np.ones([back_ann.shape[0],6,6])
    all_bboxes = np.zeros([data.shape[0],6,4])
    
    for row in data[data.columns[1:]].iterrows():
        idx = row[0]
        tmp_vals = list(row[1].values)
        final_array = [list(arr) for arr in tmp_vals]
        all_bboxes[idx] = final_array

    ys = np.concatenate([all_bboxes,categories],
                        axis=-1).reshape(data.shape[0],-1)
    
    return ys

