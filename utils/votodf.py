#!/usr/bin/env python

import os
import sys
import glob

import pandas as pd
import numpy as np

import xmltodict

"""
Parse the multi object annotation PASCAL VOC data and convert to
pandas DataFrame. This frame can be later convrted to HD5 format
for distribution.
"""

def parse_pascal_voc(xml_file_path: str) -> dict:
    """
        Parse the PASCAL VOC XML files and create csv file of annotation
        :param xml_file_path: xml file path
        :returns annotation_info: dictionary contaning annotation information
    """

    xml_data = xmltodict.parse(open(xml_file_path,'rb'))

    # bndbox = xml_data['annotation' ][ 'object' ][ 'bndbox' ]
    # bndbox_data = np.array([ int(bndbox[ 'xmin' ]) ,
    # int(bndbox[ 'ymin' ]) ,
    # int(bndbox[ 'xmax' ]) ,
    # int(bndbox[ 'ymax' ]) ])

    annotation_info = dict()

    objects_ann = xml_data['annotation' ][ 'object' ]
    annotation_info["filename"] = xml_data["annotation"]["filename"]
    for object_info in objects_ann:
        bndbox = object_info['bndbox']
        bndbox_data = np.array([ int(bndbox[ 'xmin' ]) ,
        int(bndbox[ 'ymin' ]) ,
        int(bndbox[ 'xmax' ]) ,
        int(bndbox[ 'ymax' ]) ])

        annotation_info[object_info["name"]] = bndbox_data

    return annotation_info

def voc_files_to_df(voc_file_path : str) -> pd.DataFrame:
    """
        Convert a set of PASCAL VOC files to pandas DataFrame
        :param voc_file_path: Path to voc files (XML format)
        :returns annotation_info: Annotation info DataFrame
    """
    annotation_info = None

    anno_datas = list()

    xml_fille_paths = glob.glob(voc_file_path+"/*.xml")

    for xml_file in xml_fille_paths:
        anno_d = parse_pascal_voc(xml_file)
        anno_datas.append(anno_d)
    
    annotation_info = pd.DataFrame(anno_datas)
    
    return annotation_info

if __name__ == "__main__":
    voc_data = voc_files_to_df("300")
    print(voc_data.head())