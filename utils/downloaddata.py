#!/usr/bin/env python

import os
import sys 
import zipfile
import requests
from tqdm import tqdm


DATA_URL = "https://www.idrbt.ac.in//assets/pdf/Faculty%20Profiles/IDRBT%20Cheque%20Image%20Dataset.zip"

def download_image_data(output_path : str) -> dict:
    """ Donload the IDRBT cheque image and unzip it
        :params output_path: Directorypath to worte the data
        :returns data_locations: Unzipped data information
    """
    file_name = DATA_URL.split("/")[-1].replace("%20","_")
    clean_dir_name = "IDRBT_Cheque_Image_Dataset"

    data_set = requests.get(DATA_URL, stream = True, verify=False)

    with open(output_path + file_name, 'wb') as zip_handle:
        for data in tqdm(data_set.iter_content(chunk_size=2048)):
            if data:
                zip_handle.write(data)

    with zipfile.ZipFile(output_path + file_name) as zip_file:
        zip_file.extractall(output_path)
    
    os.rename(output_path + "IDRBT Cheque Image Dataset",
    output_path + clean_dir_name)

    data_locations = {"images" : f"{output_path}{clean_dir_name}/300/",
    'excel_file' : f"{output_path}{clean_dir_name}/DATA.xlsx"}

    return data_locations


if __name__ == "__main__":
    data_detals = download_image_data(".")
    print(data_detals)