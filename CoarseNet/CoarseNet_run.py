"""Code for CoarseNet in paper "Robust Minutiae Extractor: Integrating Deep Networks and Fingerprint Domain Knowledge" at ICB 2018
  https://arxiv.org/pdf/1712.09401.pdf

  If you use whole or partial function in this code, please cite paper:

  @inproceedings{Nguyen_MinutiaeNet,
    author    = {Dinh-Luan Nguyen and Kai Cao and Anil K. Jain},
    title     = {Robust Minutiae Extractor: Integrating Deep Networks and Fingerprint Domain Knowledge},
    booktitle = {The 11th International Conference on Biometrics, 2018},
    year      = {2018},
    }
"""

import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime
import torch

from MinutiaeNet_utils import *
from CoarseNet_utils import *
from CoarseNet_model import *

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# mode = 'inference'
mode = 'deploy'

deploy_set    = ['../Dataset/CoarseNet_train/']
inference_set = ['../Dataset/CoarseNet_test/']

pretrain_dir = '../Models/CoarseNet.h5'
FineNet_dir  = '../Models/FineNet.h5'
output_dir   = '../output_CoarseNet/' + datetime.now().strftime('%Y%m%d-%H%M%S')


def main():
    if mode == 'deploy':
        out = '../output_CoarseNet/deployResults/' + datetime.now().strftime('%Y%m%d-%H%M%S')
        logging = init_log(out)
        for folder in deploy_set:
            deploy_with_GT(folder, output_dir=out, model_path=pretrain_dir,
                           FineNet_path=FineNet_dir, device=device)
    elif mode == 'inference':
        out = '../output_CoarseNet/inferenceResults/' + datetime.now().strftime('%Y%m%d-%H%M%S')
        logging = init_log(out)
        for folder in inference_set:
            inference(folder, output_dir=out, model_path=pretrain_dir,
                      FineNet_path=FineNet_dir, file_ext='.bmp',
                      isHavingFineNet=False, device=device)


if __name__ == '__main__':
    main()
