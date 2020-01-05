#!/usr/bin/env python

import os
import sys

import pandas as pd
import pytest
import logging

logging.basicConfig(format='%(process)d-%(levelname)s-%(message)s')

sys.path.append(os.path.join(os.path.dirname(__file__)))
sys.path.append("..")

from utils import  (parse_pascal_voc,
                     voc_files_to_df)


def test_parse_voc():
    """
    Test the parsing VOC XMl and retrun dict
    """
    logging.info("Start the VOC xml parse test")
    
    xml_file_path = "Cheque083654.xml"
    
    voc_dict = parse_pascal_voc(xml_file_path)
    logging.info("Data is {0}".format(voc_dict))
    
    assert voc_dict["filename"].replace(" ","") == xml_file_path.replace("xml","tif")
    
    logging.info("test voc parse complated")

def test_voc_todf():
    """
    Test the parsing VOC XMl and retrun dict
    """
    logging.info("Start the VOC xml to DataFrame")
    
    xml_file_path = "Cheque083654.xml"
    
    voc_dict = parse_pascal_voc(xml_file_path)
    
    data_df = pd.DataFrame([voc_dict])
    
    logging.info("The DataFrame is {0}".format(data_df))
    
    assert data_df.shape[0] == 1
    
    logging.info("Test voc to DataFrame complated")
   